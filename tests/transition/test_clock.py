from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from football_transition.core.rules import GameState, TransitionOutcome, advance_period, apply_outcome
from football_transition.transition.clock import (
    CALLERS,
    LEVELS,
    N_FEATURES,
    TEMPOS,
    BetweenPlayClock,
    Choice,
    ClockDecision,
    EmpiricalClockPolicy,
    clock_bucket,
    clock_zone,
    km_quantiles,
    margin_bucket,
    survival,
)

RUNOFF = {"hurry": 15.0, "normal": 35.0, "drain": 39.0}


def flat(value: float) -> np.ndarray:
    return np.full(len(LEVELS), value)


@pytest.fixture
def clock() -> BetweenPlayClock:
    runoff = {f"{restart}|{tempo}|any": flat(seconds - (4.0 if restart == "ready" else 0.0))
              for restart in ("running", "ready") for tempo, seconds in RUNOFF.items()}
    delay = {"running|offense|any": flat(2.0), "running|defense|any": flat(1.0)}
    tempo = Choice(np.zeros((3, N_FEATURES)), np.zeros(3))
    never = {c: Choice(np.zeros((1, N_FEATURES)), np.array([-50.0])) for c in CALLERS}
    return BetweenPlayClock(runoff, delay, tempo, never)


def dead_ball(quarter: int, seconds: float, restart: str = "running", **kwargs) -> GameState:
    return GameState("A", "B", 60.0, quarter=quarter, seconds_remaining=seconds, clock_restart=restart, **kwargs)


def advance(clock, state, tempo="normal", timeout=None):
    return clock.advance(state, ClockDecision(tempo, timeout), np.random.default_rng(0))


@pytest.mark.parametrize("quarter", [2, 4])
def test_stopped_clock_waits_for_the_snap(clock, quarter):
    result = advance(clock, dead_ball(quarter, 90.0, "snap"), "drain")
    assert result.runoff_seconds == 0 and result.state.seconds_remaining == 90.0
    assert result.info["clock_event"] == "snap"


@pytest.mark.parametrize(("tempo", "restart", "expected"),
                         [("hurry", "running", 15.0), ("normal", "running", 35.0), ("drain", "running", 39.0),
                          ("normal", "ready", 31.0)])
def test_runoff_follows_tempo_and_restart(clock, tempo, restart, expected):
    result = advance(clock, dead_ball(4, 600.0, restart), tempo)
    assert result.runoff_seconds == expected
    assert result.state.seconds_remaining == 600.0 - expected
    assert result.state.clock_restart == "snap"
    # The returned state is at the snap: advancing again runs no clock.
    assert advance(clock, result.state, tempo).runoff_seconds == 0


@pytest.mark.parametrize(("quarter", "seconds", "event", "runoff"), [
    (1, 200.0, "snap", 20.0),
    (2, 130.0, "two_minute_warning", 10.0),
    (3, 12.0, "period_end", 12.0),
])
def test_penalty_runoff_uses_its_own_distribution_and_boundaries(clock, quarter, seconds, event, runoff):
    clock = replace(clock, penalty_runoff={"accepted_live": flat(20.0)})
    clock = BetweenPlayClock.from_json(clock.to_json())
    state = dead_ball(quarter, seconds, "ready", clock_context="accepted_live")
    result = advance(clock, state)
    assert result.runoff_seconds == runoff
    assert result.info["clock_event"] == event
    assert result.state.clock_context != "accepted_live"


def test_penalty_runoff_honors_tempo_and_declined_limit(clock):
    clock = replace(clock, penalty_runoff={
        "declined_live": flat(20.0), "declined_live|hurry": flat(12.0), "declined_live|drain": flat(38.0),
    })
    state = dead_ball(1, 200.0, "ready", clock_context="declined_live")
    assert [advance(clock, state, t).runoff_seconds for t in ("hurry", "normal", "drain")] == [12, 20, 38]


def test_legacy_clock_applies_enforcement_limit_without_a_penalty_table(clock):
    clock = BetweenPlayClock.from_json(clock.to_json())
    state = dead_ball(1, 200.0, "ready", clock_context="accepted_live")
    assert advance(clock, state, "drain").runoff_seconds == 25


@pytest.mark.parametrize("quarter", [2, 4])
def test_two_minute_warning_stops_a_running_clock(clock, quarter):
    result = advance(clock, dead_ball(quarter, 140.0))
    assert result.info["clock_event"] == "two_minute_warning"
    assert (result.state.seconds_remaining, result.runoff_seconds) == (120.0, 20.0)
    assert result.state.clock_restart == "snap"


@pytest.mark.parametrize("quarter", [1, 3])
def test_no_warning_in_odd_quarters(clock, quarter):
    result = advance(clock, dead_ball(quarter, 140.0))
    assert result.info["clock_event"] == "snap" and result.state.seconds_remaining == 105.0


def test_warning_is_given_only_once(clock):
    assert advance(clock, dead_ball(4, 120.0)).state.seconds_remaining == 85.0


def test_timeout_stops_the_clock_and_charges_the_caller(clock):
    result = advance(clock, dead_ball(4, 100.0, defense_timeouts=2), timeout="defense")
    state = result.state
    assert (state.seconds_remaining, state.defense_timeouts, state.offense_timeouts) == (99.0, 1, 3)
    assert result.info["clock_event"] == "timeout" and result.info["timeout"] == "defense"
    offense = advance(clock, dead_ball(2, 50.0), timeout="offense").state
    assert (offense.seconds_remaining, offense.offense_timeouts) == (48.0, 2)


def test_timeout_on_a_stopped_clock_costs_no_time(clock):
    result = advance(clock, dead_ball(4, 100.0, "snap"), timeout="offense")
    assert result.state.seconds_remaining == 100.0 and result.state.offense_timeouts == 2


def test_a_timeout_just_before_the_boundary_is_called_at_once(clock):
    # The 1 s delay table has no mass before 2:00, so the timeout is called at once.
    result = advance(clock, dead_ball(4, 121.0), timeout="defense")
    assert result.info["clock_event"] == "timeout"
    assert result.state.seconds_remaining == 121.0 and result.state.defense_timeouts == 2
    # Without a timeout the running clock still stops at the warning.
    assert advance(clock, dead_ball(4, 121.0)).info["clock_event"] == "two_minute_warning"


def test_timeout_requires_one_left(clock):
    with pytest.raises(ValueError, match="no timeouts"):
        advance(clock, dead_ball(4, 100.0, offense_timeouts=0), timeout="offense")


@pytest.mark.parametrize("quarter", [2, 4])
def test_running_out_the_clock_ends_the_period(clock, quarter):
    result = advance(clock, dead_ball(quarter, 30.0), "drain")
    assert result.state.phase == "period_end" and result.state.resume_phase == "scrimmage"
    assert result.state.seconds_remaining == 0 and result.runoff_seconds == 30.0
    # A timeout with half a second left is called at once and charged.
    late = advance(clock, dead_ball(quarter, 0.5), timeout="defense")
    assert late.state.seconds_remaining == 0.5 and late.state.defense_timeouts == 2


def test_live_play_through_two_minutes_stops_the_clock():
    gain = TransitionOutcome("normal", 4.0)
    for quarter, restart in ((2, "snap"), (4, "snap"), (3, "running")):
        state = dead_ball(quarter, 125.0, "snap")
        assert apply_outcome(state, "run", gain, elapsed_seconds=6.0).clock_restart == restart
    after_warning = apply_outcome(dead_ball(4, 120.0, "snap"), "run", gain, elapsed_seconds=6.0)
    assert after_warning.clock_restart == "running"


def test_timeouts_follow_teams_and_reset_at_halftime():
    state = dead_ball(2, 30.0, "snap", offense_timeouts=1, defense_timeouts=2)
    turnover = apply_outcome(state, "dropback", TransitionOutcome("interception", 10.0), elapsed_seconds=5.0)
    assert (turnover.offense, turnover.offense_timeouts, turnover.defense_timeouts) == ("B", 2, 1)
    q2 = advance_period(replace(state, seconds_remaining=0.0, phase="period_end", resume_phase="scrimmage"),
                        second_half_kicking_team="A")
    assert (q2.quarter, q2.offense_timeouts, q2.defense_timeouts) == (3, 3, 3)
    q1 = replace(state, quarter=1, seconds_remaining=0.0, phase="period_end", resume_phase="scrimmage")
    assert advance_period(q1).offense_timeouts == 1


def test_game_state_rejects_impossible_timeout_counts():
    with pytest.raises(ValueError, match="timeouts"):
        dead_ball(1, 100.0, offense_timeouts=4)


def test_clock_and_margin_buckets():
    assert clock_bucket(1, 30) == clock_bucket(3, 800) == 0
    assert [clock_bucket(2, s) for s in (30, 31, 60, 120, 121, 180, 900)] == [1, 2, 2, 3, 4, 5, 9]
    assert clock_bucket(4, 30) == 10 and clock_bucket(4, 900) == 18
    assert [margin_bucket(d) for d in (-21, -17, -16, -9, -8, -1, 0, 1, 8, 9, 16, 17)] == [
        0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6]
    cases = ((2, 60), (4, 61), (4, 120), (4, 121), (2, 160), (2, 161), (3, 30))
    assert [clock_zone(q, s) for q, s in cases] == [
        "final_minute", "final_2m", "final_2m", "pre_warning", "pre_warning", "early", "early"]


def test_fit_pools_small_cells_and_shrinks_rates():
    rng = np.random.default_rng(1)
    n = 400
    events = pd.DataFrame({
        "restart": "running", "kind": "snap", "tempo": np.repeat(["hurry", "normal", "drain"], [100, 200, 100]),
        "runoff": rng.uniform(10, 40, n), "delay": np.nan, "caller": None, "quarter": 1, "dead": 600.0,
        "zone": "early", "score_diff": 0, "offense_timeouts": 3, "defense_timeouts": 3})
    events.loc[100:129, ["kind", "delay", "caller"]] = ["timeout", 1.0, "defense"]
    events.loc[130:159, ["kind", "delay", "caller"]] = ["timeout", 2.0, "offense"]
    with pytest.raises(ValueError, match="fallback"):
        BetweenPlayClock.fit(events[events.tempo != "drain"])
    model = BetweenPlayClock.fit(events)
    assert "running|normal|early" in model.runoff and "running|normal|final_minute" not in model.runoff
    assert np.array_equal(model.runoff_table("running", "normal", "final_minute"), model.runoff["running|normal|any"])
    # One situation: the unpenalised intercepts reproduce the observed shares.
    mix, calls = EmpiricalClockPolicy(model).probabilities(dead_ball(1, 600.0))
    assert mix == pytest.approx([100 / 340, 140 / 340, 100 / 340], abs=1e-3)
    assert calls["defense"] == pytest.approx(30 / n, abs=1e-3)


# -------------------------------------------------------------- shipped artifact


@pytest.fixture(scope="module")
def fitted() -> BetweenPlayClock:
    return BetweenPlayClock.load()


def median(table: np.ndarray) -> float:
    return float(np.interp(0.5, LEVELS, table))


def test_fitted_runoff_orders_tempos(fitted):
    for zone in ("early", "final_2m"):
        hurry, normal, drain = (median(fitted.runoff_table("running", t, zone)) for t in TEMPOS)
        assert 8 < hurry < normal < drain <= 41
    assert median(fitted.runoff_table("ready", "normal", "early")) < median(
        fitted.runoff_table("running", "normal", "early"))
    assert median(fitted.delay_table("running", "defense", "final_2m")) < 3


def test_empirical_policy_late_in_the_half(fitted):
    policy = EmpiricalClockPolicy(fitted)
    mix = lambda state: dict(zip(TEMPOS, policy.probabilities(state)[0]))
    calls = lambda state: policy.probabilities(state)[1]
    # Q4, final 2:00: a leader drains; a one-score trailer hurries.
    leader = mix(dead_ball(4, 100.0, offense_score=21, defense_score=17))
    assert leader["drain"] > 0.5 and leader["hurry"] < 0.05
    assert mix(dead_ball(4, 100.0, offense_score=17, defense_score=21))["hurry"] > 0.6
    # A defense down one score stops the clock far more often than one down three.
    assert calls(dead_ball(4, 100.0, offense_score=21, defense_score=17))["defense"] > 2 * calls(
        dead_ball(4, 100.0, offense_score=38, defense_score=17))["defense"]
    # Q2: the offense saves its timeouts for the final minute.
    assert calls(dead_ball(2, 40.0))["offense"] > 4 * calls(dead_ball(2, 100.0))["offense"]
    # Q4 with 10:00 left, three scores down already hurries; a tied game does not.
    assert mix(dead_ball(4, 600.0, offense_score=0, defense_score=21))["hurry"] > 3 * mix(dead_ball(4, 600.0))["hurry"]
    # No timeouts left: none is chosen.
    rng = np.random.default_rng(3)
    broke = dead_ball(4, 100.0, offense_score=21, defense_score=17, offense_timeouts=0, defense_timeouts=0)
    assert all(policy(broke, rng).timeout is None for _ in range(400))


def test_km_quantiles_account_for_censoring():
    times = np.arange(1.0, 101.0)
    uncensored = km_quantiles(times, np.zeros(100, bool))
    assert uncensored[0] == 1.0 and uncensored[-1] == 100.0
    # The longest half is only known to exceed 50 s: those runoffs stay in the upper half.
    censored = km_quantiles(np.minimum(times, 50.0), times > 50)
    assert np.allclose(censored[LEVELS < 0.49], uncensored[LEVELS < 0.49])
    assert (censored[LEVELS > 0.5] == 50.0).all()
    assert np.quantile(np.minimum(times, 50.0)[times <= 50], 0.75) < censored[np.searchsorted(LEVELS, 0.75)]


def test_a_chosen_timeout_is_called_before_the_warning_or_period_end(clock):
    spread = replace(clock, delay={"running|offense|any": np.linspace(0.0, 40.0, len(LEVELS)),
                                   "running|defense|any": np.linspace(0.0, 40.0, len(LEVELS))})
    rng = np.random.default_rng(4)
    for quarter, seconds, floor in ((4, 130.0, 120.0), (2, 8.0, 0.0)):
        for _ in range(200):
            result = spread.advance(dead_ball(quarter, seconds), ClockDecision("normal", "defense"), rng)
            assert result.info["clock_event"] == "timeout" and result.state.seconds_remaining > floor


def test_survival_counts_values_that_reach_the_point():
    table = np.concatenate([np.linspace(30.0, 39.0, 15), np.full(len(LEVELS) - 15, 40.0)])
    assert survival(table, 40.0) == pytest.approx(1 - LEVELS[14], abs=0.01)
    assert survival(table, 40.01) == 0.0 and survival(table, 30.0) == 1.0
