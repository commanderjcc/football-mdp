"""End-of-half game: matrix solver, planning laws, possession solver and the game loop.

Everything here runs on synthetic kernel parameters and a closed-form leaf,
so CI needs no local data; the shipped special-teams and clock models load
from the package.
"""

import numpy as np
import pytest

from football_transition.core.rules import GameState
from football_transition.game.coaches import EmpiricalCoach, Planner, SolverCoach, kneel_out
from football_transition.game.laws import N_TIME_GROUPS, split_mass, table_pmf
from football_transition.game.matrix import _lp, solve_game, solve_games
from football_transition.game.play import HalfContext, play_half
from football_transition.game.possession import ACTIONS, NT
from football_transition.kernel.data import N_BANDS, N_BINS, N_TURNOVER_BINS, SACK_BINS
from football_transition.kernel.sampler import KernelParameters, ScrimmageKernel
from football_transition.transition import Models
from football_transition.transition.clock import LEVELS

HORIZON = 12


def synthetic_params() -> KernelParameters:
    rng = np.random.default_rng(0)
    mech = np.tile([0.62, 0.25, 0.07, 0.04, 0.02], (4, 4, N_BANDS, 1))
    mech[:, :, :, 0] += rng.uniform(-0.05, 0.05, (4, 4, N_BANDS))  # call-dependent completion rates
    mech /= mech.sum(-1, keepdims=True)
    gain = rng.gamma(2.0, 1.0, (4, 4, N_BANDS, N_BINS))
    gain[..., 3] += 1.0  # mass near the line of scrimmage
    sack = np.ones((4, 4, N_BANDS, SACK_BINS))
    sack[..., 2] += 3.0
    return KernelParameters(mech=mech, gain=gain / gain.sum(-1, keepdims=True), sack=sack / sack.sum(-1, keepdims=True),
                            oob=np.full((4, N_BINS), 0.2), time_mu=np.full((4, N_TIME_GROUPS), np.log(5.0)),
                            time_sigma=np.full((4, N_TIME_GROUPS), 0.3),
                            turnover=np.ones((2, 3, 4, N_TURNOVER_BINS)), turnover_td=np.full((2, 3, 4), 0.05))


def leaf(margin, quarter, seconds, yardline_100, down, yards_to_go, own_timeouts, opp_timeouts,
         receives_second_half):
    game = (4 - np.asarray(quarter)) * 900 + np.asarray(seconds, float)
    edge = (np.asarray(margin, float) + 3 * (0.6 - np.asarray(yardline_100) / 100) - 0.3 * (np.asarray(down) - 1)
            + 0.2 * (np.asarray(own_timeouts) - np.asarray(opp_timeouts)))
    return 1 / (1 + np.exp(-edge / np.sqrt(1 + game / 20)))


@pytest.fixture(scope="module")
def planner() -> Planner:
    return Planner(synthetic_params(), Models.load(), leaf, horizon=HORIZON)


# ------------------------------------------------------------------ matrix games

def test_matrix_games_match_linear_programming():
    rng = np.random.default_rng(1)
    for shape in ((4, 4), (4, 3), (3, 4), (2, 4), (1, 3)):
        games = rng.random((300, *shape))
        games[::4] = np.round(games[::4] * 2) / 2  # degenerate ties
        value, row, col, _ = solve_games(games)
        np.testing.assert_allclose(value, [_lp(g)[0] for g in games], atol=1e-9)
        gap = np.einsum("imn,in->im", games, col).max(1) - np.einsum("im,imn->in", row, games).min(1)
        assert gap.max() < 1e-9
        np.testing.assert_allclose(row.sum(1), 1)
        np.testing.assert_allclose(col.sum(1), 1)


def test_matrix_hint_reuses_support_without_changing_values():
    rng = np.random.default_rng(2)
    games = rng.random((500, 4, 4))
    value, _, _, chosen = solve_games(games)
    hinted, _, _, again = solve_games(games + 1e-6, hint=chosen)
    np.testing.assert_allclose(hinted, value + 1e-6, atol=1e-9)
    assert (again == chosen).mean() > 0.95


def test_matching_pennies_and_saddle():
    value, row, col = solve_game(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert value == pytest.approx(0.5)
    np.testing.assert_allclose(row, [0.5, 0.5])
    value, row, col = solve_game(np.array([[3.0, 1.0], [2.0, 0.0]]))
    assert value == 1.0 and row[0] == 1.0 and col[1] == 1.0


# ------------------------------------------------------------------ laws

def test_split_mass_preserves_the_mean_and_minimum():
    values = np.array([0.6, 1.25, 7.9, 3.0])
    pmf = split_mass(values)
    assert pmf.sum() == pytest.approx(1)
    assert np.arange(pmf.size) @ pmf == pytest.approx(values.mean())
    assert split_mass(np.array([0.3, 0.7]), minimum=1)[0] == 0


def test_timeout_delay_is_conditioned_below_the_boundary(planner):
    laws = planner.laws(4)
    table = laws.delay[("offense", "final_minute")]
    rng = np.random.default_rng(3)
    from football_transition.transition.clock import _sample
    for available in (2, 5, 20):
        pmf = laws.delay_pmf("offense", "final_minute", available)
        assert pmf.size == available and pmf.sum() == pytest.approx(1)
        simulated = np.mean([_sample(table, rng, below=available) for _ in range(20000)])
        assert np.arange(available) @ pmf == pytest.approx(simulated, abs=0.25)


def test_table_pmf_matches_quantile_mean():
    table = np.linspace(2.0, 40.0, LEVELS.size)
    pmf = table_pmf(table)
    assert np.arange(pmf.size) @ pmf == pytest.approx(table.mean())


# ------------------------------------------------------------------ possession solver

@pytest.fixture(scope="module")
def solved(planner):
    return {m: planner.tables("possession", 4, m, False) for m in (-2, 1)}


def test_values_are_probabilities_and_monotone_in_timeouts(solved):
    for game, tables in solved.values():
        snap = tables.snap[1:]
        assert np.isfinite(snap).all() and snap.min() >= -1e-6 and snap.max() <= 1 + 1e-6
        # Extra timeouts are options: never worse for their owner.
        assert (np.diff(snap, axis=2) >= -1e-5).all()
        assert (np.diff(snap, axis=3) <= 1e-5).all()


def test_an_extra_down_never_hurts(solved):
    # Holds up to the kneel-out floor's slack (a lower bound) while the opponent's new possessions
    # can be knelt out (O has at most two timeouts here); otherwise it rests on the leaf.
    for game, tables in solved.values():
        snap = tables.snap.reshape(tables.snap.shape[0], -1, 4, game.k, NT, NT)[..., :3, :]
        assert (np.diff(snap, axis=2) <= 1e-3).all()


def test_a_leader_who_can_kneel_out_ends_the_half(planner):
    cont = planner.game(4, 0, False).cont
    # O trails by 3 with no timeouts: the opponent's ball is a loss, not the leaf's few percent.
    assert cont.opp_ball(-3)[1:, :95, 0, :].max() < 1e-5
    assert cont.own_ball(3)[1:, :95, :, 0].min() > 1 - 1e-5
    # Against three timeouts, kneels cannot outlast the clock and the leaf decides.
    assert 0.01 < cont.opp_ball(-3)[HORIZON, 50, 3, 0] < 0.99
    # Kneeling from the 1-yard line concedes a safety, so it is no floor there.
    assert cont.own_ball(1)[4, 98, 0, 0] < 0.99
    kneel = Planner(planner.params, planner.models, leaf, horizon=180).game(4, 0, False).cont.kneel_out()
    assert (kneel[121:] == 0).all()  # the two-minute warning would stop a runoff


def test_kneel_out_probability_is_a_lower_bound_on_the_simulator(planner):
    from football_transition.transition.clock import _sample, clock_zone
    from football_transition.transition.step import KNEEL_SECONDS

    kneel = Planner(planner.params, planner.models, leaf, horizon=120).game(4, 0, False).cont.kneel_out()
    clock, rng, n = planner.models.clock, np.random.default_rng(4), 4000
    for t, timeouts in ((120, 0), (90, 0), (70, 1), (45, 2)):
        done = 0
        for _ in range(n):  # four kneels; the defense stops the first runoffs with its timeouts
            left = t
            for i in range(4):
                left -= KNEEL_SECONDS
                if i < 3 and i >= timeouts and left > 0:
                    left -= _sample(clock.runoff_table("running", "drain", clock_zone(4, left)), rng)
            done += left <= 0
        p = done / n
        assert kneel[t, timeouts] <= p + 3 * np.sqrt(p * (1 - p) / n) + 1e-9
    assert 0.5 < kneel[120, 0] < 1  # drain runoffs can fall short of the play clock


def test_kneel_out_bound_holds_when_zone_runoffs_cross(planner):
    from dataclasses import replace

    from football_transition.game.laws import drain_floor
    from football_transition.game.possession import Continuation

    class Clock:  # 3 s runoffs before the final minute, 45 s inside it
        def runoff_table(self, restart, tempo, zone):
            return np.full(LEVELS.size, 45.0 if zone == "final_minute" else 3.0)

    laws = replace(planner.laws(4), horizon=70, drain_floor=drain_floor(Clock()))
    # From 66 s the simulator drains 3 + 3 + 45 s plus four kneels and leaves 12 s.
    assert Continuation(laws, leaf, False).kneel_out()[66, 0] == 0


def test_leading_offense_kneels_out_the_clock(solved):
    game, tables = solved[1]
    decision = game.snap_decision(tables, 10, 70, 1, 10, 3, 0)
    assert decision.value == pytest.approx(1.0, abs=1e-6)
    assert decision.offense[ACTIONS.index("kneel")] == 1.0


def test_trailing_offense_kicks_the_winning_field_goal(solved):
    game, tables = solved[-2]
    decision = game.snap_decision(tables, 3, 8, 4, 5, 0, 0)
    assert decision.offense[ACTIONS.index("field_goal")] == 1.0
    assert decision.value > 0.8


def test_clock_choices_follow_the_score(solved):
    trailing = solved[-2][0].clock_options(solved[-2][1], HORIZON, 50, 2, 5, 2, 2)
    leading = solved[1][0].clock_options(solved[1][1], HORIZON, 50, 2, 5, 2, 2)
    assert trailing.offense_calls_timeout or trailing.best_tempo == "hurry"
    assert not trailing.defense_calls_timeout  # the leading defense lets the clock run
    assert not leading.offense_calls_timeout


def test_strategies_are_distributions(planner, solved):
    lindsey = planner.tables("lindsey", 4, -2, False)
    for game, tables in (solved[-2], lindsey):
        decision = game.snap_decision(tables, 8, 40, 2, 7, 1, 2)
        assert decision.offense.sum() == pytest.approx(1)
        assert decision.defense.sum() == pytest.approx(1)
        assert decision.payoff.shape == (4, len(game.calls))


def test_tables_from_snap_values_give_the_same_decisions(solved):
    game, tables = solved[-2]
    rebuilt = game.from_snap(tables.snap, solved=True)
    for args in ((HORIZON, 40, 2, 7, 1, 2), (6, 20, 3, 4, 0, 3)):
        a, b = game.snap_decision(tables, *args), game.snap_decision(rebuilt, *args)
        np.testing.assert_allclose(a.payoff, b.payoff, atol=1e-6)
        np.testing.assert_allclose(a.special, b.special, atol=1e-6)


# ------------------------------------------------------------------ game loop

def test_kneel_rule():
    state = GameState("A", "B", 70, down=1, offense_score=7, defense_score=3, quarter=4, seconds_remaining=100,
                      defense_timeouts=0)
    assert kneel_out(state)
    coach = EmpiricalCoach(None, None)  # a kneel-out never consults the fitted policies
    assert coach.snap(HalfContext(4), state, "offense", np.random.default_rng(0)) == "kneel"
    after = GameState("A", "B", 71, down=2, yards_to_go=11, offense_score=7, defense_score=3, quarter=4,
                      seconds_remaining=99.25, clock_restart="running", defense_timeouts=0)  # after the kneel
    assert coach.clock(HalfContext(4), after, "offense", np.random.default_rng(0)) == ("drain", False)
    assert not kneel_out(GameState("A", "B", 70, down=1, offense_score=7, defense_score=3, quarter=4,
                                   seconds_remaining=100, defense_timeouts=3))
    assert not kneel_out(GameState("A", "B", 98, down=1, yards_to_go=10, offense_score=7, defense_score=3,
                                   quarter=4, seconds_remaining=4, defense_timeouts=0))  # a safety


@pytest.mark.parametrize("margin", [-3, 0, 3])
def test_solver_coaches_finish_the_half(planner, margin):
    kernel = ScrimmageKernel({}, None, synthetic_params())
    coach = SolverCoach(planner, "possession")
    start = GameState("A", "B", 45, down=1, yards_to_go=10, offense_score=10 + margin, defense_score=10, quarter=4,
                      seconds_remaining=HORIZON, offense_timeouts=1, defense_timeouts=NT - 1)
    for seed in range(3):
        result = play_half(start, "A", {"A": coach, "B": coach}, HalfContext(4), kernel=kernel,
                           models=planner.models, rng=np.random.default_rng(seed),
                           end_value=lambda m: planner.end_value(4, m, False))
        assert result.status == "complete"
        assert result.utility == (1.0 if result.margin > 0 else 0.5 if result.margin == 0 else 0.0)
