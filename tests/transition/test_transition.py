from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from football_transition.core.rules import GameState, UnsupportedTransitionError, apply_outcome
from football_transition.kicking import KickoffEndpoint, KickoffTransition, PuntTransition
from football_transition.transition import (
    DRIVE_RESULTS,
    BetweenPlayClock,
    ClockDecision,
    EmpiricalScrimmageKernel,
    Models,
    TryModel,
    baseline_policy,
    field_goal_outcome,
    kickoff_outcome,
    punt_outcome,
    simulate_drive,
    step,
)
from football_transition.transition.kernel import field_band, legal_outcome
from football_transition.transition.step import KICKOFF_ACTIONS, SCRIMMAGE_ACTIONS, TRY_ACTIONS

DATASET = Path(__file__).resolve().parents[2] / "data/dataset/scrimmage.parquet"
needs_data = pytest.mark.skipif(not DATASET.exists(), reason="local scrimmage dataset not built")


@pytest.fixture(scope="module")
def models() -> Models:
    return Models.load()


@pytest.fixture(scope="module")
def kernel() -> EmpiricalScrimmageKernel:
    if not DATASET.exists():
        pytest.skip("local scrimmage dataset not built")
    return EmpiricalScrimmageKernel.load(DATASET)


def scrimmage(yardline: float = 75.0, **kwargs) -> GameState:
    return GameState("A", "B", yardline, **kwargs)


def test_punt_adapter_round_trips(models):
    rng = np.random.default_rng(0)
    seen = Counter()
    for yardline in (99.0, 90.0, 75.0, 60.0, 45.0, 35.0):
        for down in (1, 4):
            state = scrimmage(yardline, down=down, yards_to_go=min(10.0, yardline))
            for _ in range(60):
                punt = models.punt.sample(yardline, rng=rng, game_date=models.game_date)
                if punt.points == 2:
                    continue
                outcome, seconds = punt_outcome(state, punt)
                after = apply_outcome(state, "punt", outcome, elapsed_seconds=seconds)
                seen[outcome.event] += 1
                if outcome.event in {"normal", "kick_blocked"}:
                    assert after.offense == "B" and after.yardline_100 == punt.yardline_100
    assert seen["normal"] > 0


def test_punt_adapter_rare_cells():
    state = scrimmage(70.0, down=4, yards_to_go=5.0)
    recovered = apply_outcome(state, "punt", punt_outcome(state, PuntTransition("muff", "kicking", 30))[0],
                              elapsed_seconds=5)
    assert (recovered.offense, recovered.yardline_100, recovered.down) == ("A", 30, 1)
    blocked = apply_outcome(state, "punt", punt_outcome(state, PuntTransition("blocked", "kicking", 78))[0],
                            elapsed_seconds=5)
    assert blocked.offense == "B" and blocked.yardline_100 == 22  # 4th-down block short of the line
    ret_td = apply_outcome(state, "punt", punt_outcome(state, PuntTransition("return", "receiving", None, -6))[0],
                           elapsed_seconds=5)
    assert ret_td.phase == "try" and ret_td.offense == "B" and ret_td.offense_score == 6
    with pytest.raises(UnsupportedTransitionError):
        punt_outcome(state, PuntTransition("muff", "kicking", None, 2))


@pytest.mark.parametrize(("punt", "expected", "plays", "offense", "phase"), [
    (PuntTransition("muff", "kicking", 30), "other", 2, "A", "period_end"),
    (PuntTransition("muff", "receiving", 70), "punt", 1, "B", "scrimmage"),
    (PuntTransition("blocked", "kicking", 78), "punt", 1, "B", "scrimmage"),
    (PuntTransition("return", "receiving", None, -6), "punt", 1, "B", "try"),
    (PuntTransition("muff", "kicking", None, 6), "punt", 1, "A", "try"),
])
def test_drive_punt_recovery(monkeypatch, models, punt, expected, plays, offense, phase):
    monkeypatch.setattr(models.punt, "sample", lambda *args, **kwargs: punt)
    calls = []

    def policy(state, rng):
        calls.append(state)
        return ("punt" if len(calls) == 1 else "kneel"), "balanced_zone"

    # Kneel out the half: the offense drains and calls no timeouts.
    result = simulate_drive(scrimmage(70, down=4, yards_to_go=5, quarter=2, seconds_remaining=20),
                            policy, np.random.default_rng(0), kernel=None, models=models,
                            clock_policy=lambda *_: ClockDecision("drain"))
    assert (result.result, result.plays, result.state.offense, result.state.phase) == (expected, plays, offense, phase)
    if plays == 2:
        assert (calls[1].offense, calls[1].down, calls[1].yardline_100) == ("A", 1, 30)


def test_kickoff_adapter_round_trips(models):
    rng = np.random.default_rng(1)
    for kick_type, yardline in (("standard", 65.0), ("onside", 65.0), ("standard", 80.0)):
        state = GameState("A", "B", yardline, phase="kickoff")
        for _ in range(150):
            kick = models.kickoff.sample_transition(
                rng=rng, quarter_seconds_remaining=900, kick_type=kick_type, rules="dynamic_2024",
                kick_from_own_yard=100 - yardline, game_date=models.game_date)
            if kick.endpoint.kicking_points == 2:
                continue
            outcome, seconds = kickoff_outcome(state, kick)
            after = apply_outcome(state, "kickoff", outcome, elapsed_seconds=seconds)
            if kick.endpoint.possession is not None:
                expected = "A" if kick.endpoint.possession == "kicking" else "B"
                assert after.offense == expected and after.yardline_100 == kick.endpoint.yardline_100
    touchback = KickoffTransition(KickoffEndpoint("touchback", "receiving", 70), 0, 900, False)
    after = apply_outcome(GameState("A", "B", 65.0, phase="kickoff"), "kickoff",
                          kickoff_outcome(GameState("A", "B", 65.0, phase="kickoff"), touchback)[0],
                          elapsed_seconds=0)
    assert (after.offense, after.yardline_100, after.phase) == ("B", 70, "scrimmage")


def test_step_selects_kickoff_rules_by_game_date(models, monkeypatch):
    def sample_transition(*, rules, **kwargs):
        spot = {"dynamic_2024": 70, "dynamic_2025": 65}[rules]
        return KickoffTransition(KickoffEndpoint("touchback", "receiving", spot), 0, 900, False)

    monkeypatch.setattr(models.kickoff, "sample_transition", sample_transition)
    state = GameState("A", "B", 65.0, phase="kickoff")
    rng = np.random.default_rng(0)
    for day, spot in ((date(2025, 2, 9), 70), (date(2025, 9, 4), 65)):
        result = step(state, "kickoff", None, rng, kernel=None, models=replace(models, game_date=day))
        assert (result.state.offense, result.state.yardline_100) == ("B", spot)


@pytest.mark.parametrize(("yardline", "receiver_yardline"), [(30.0, 63.0), (10.0, 80.0), (13.0, 80.0), (14.0, 79.0)])
def test_missed_field_goal_spot(yardline, receiver_yardline):
    state = scrimmage(yardline, down=4, yards_to_go=min(5.0, yardline))
    outcome, seconds = field_goal_outcome(state, made=False)
    after = apply_outcome(state, "field_goal", outcome, elapsed_seconds=seconds)
    assert (after.offense, after.yardline_100) == ("B", receiver_yardline)
    made = apply_outcome(state, "field_goal", field_goal_outcome(state, made=True)[0], elapsed_seconds=seconds)
    assert made.phase == "kickoff" and made.scores["A"] == 3


def test_try_model_posterior():
    model = TryModel({"extra_point": (9, 10), "two_point": (1, 2)})
    assert model.mean("extra_point") == pytest.approx(10 / 12)
    draws = [model.probabilities(np.random.default_rng(s))["two_point"] for s in range(200)]
    assert 0 < min(draws) and max(draws) < 1 and np.mean(draws) == pytest.approx(0.5, abs=0.05)
    shipped = TryModel.load().probabilities()
    assert 0.9 < shipped["extra_point"] < 0.98 and 0.4 < shipped["two_point"] < 0.55


@needs_data
def test_kernel_outcomes_are_legal(kernel):
    rng = np.random.default_rng(2)
    for yardline in (0.5, 1.0, 3.0, 12.0, 50.0, 85.0, 97.0, 99.5):
        state = scrimmage(yardline, yards_to_go=min(10.0, yardline))
        for call in ("run", "screen", "short", "deep"):
            for defense in ("prevent", "aggressive", "balanced_man", "balanced_zone"):
                outcome, seconds = kernel.sample(state, call, defense, rng)
                apply_outcome(state, "run" if call == "run" else "dropback", outcome,
                              elapsed_seconds=min(seconds, state.seconds_remaining))
    assert field_band(5.0) == 0 and field_band(5.5) == 1 and field_band(99.9) == 6
    assert legal_outcome(scrimmage(5.0), "normal", 8.0).event == "offense_td"
    assert legal_outcome(scrimmage(97.0), "sack", -5.0).event == "safety"


@needs_data
def test_step_every_phase(kernel, models):
    rng = np.random.default_rng(3)
    for action in SCRIMMAGE_ACTIONS:
        for down in (1, 4):
            state = scrimmage(30.0, down=down, yards_to_go=5.0, seconds_remaining=200.0)
            result = step(state, action, "balanced_zone", rng, kernel=kernel, models=models)
            assert 0 <= result.elapsed_seconds <= state.seconds_remaining
            assert result.state.seconds_remaining == pytest.approx(state.seconds_remaining - result.elapsed_seconds)
            assert "event" in result.info and "foul" in result.info
    for action in TRY_ACTIONS:
        result = step(GameState("A", "B", 2.0, yards_to_go=2.0, phase="try"), action, "balanced_zone", rng,
                      kernel=kernel, models=models)
        assert result.state.phase == "kickoff" and result.elapsed_seconds == 0
    for phase, yardline in (("kickoff", 65.0), ("free_kick", 80.0)):
        for action in KICKOFF_ACTIONS:
            result = step(GameState("A", "B", yardline, phase=phase), action, "balanced_zone", rng,
                          kernel=kernel, models=models)
            assert result.state.phase in {"scrimmage", "try", "free_kick"}
    with pytest.raises(ValueError):
        step(scrimmage(phase="period_end"), "run", "balanced_zone", rng, kernel=kernel, models=models)
    with pytest.raises(ValueError):
        step(scrimmage(), "extra_point", "balanced_zone", rng, kernel=kernel, models=models)


@needs_data
def test_penalties_occur_and_last_second_fouls_are_flagged(kernel, models):
    rng = np.random.default_rng(4)
    fouls = Counter()
    for _ in range(800):
        result = step(scrimmage(60.0), "deep", "balanced_man", rng, kernel=kernel, models=models)
        fouls[result.info.get("foul_stage")] += 1
    assert fouls["presnap"] > 0 and fouls["live"] > 0
    flagged = 0
    for _ in range(400):  # one second left: any live foul must be reported, never raise
        result = step(scrimmage(60.0, seconds_remaining=1.0), "short", "aggressive", rng,
                      kernel=kernel, models=models)
        flagged += "foul_unadministered" in result.info
    assert flagged > 0


@pytest.mark.parametrize(("start", "end"), [(98.75, 99.75), (50.0, 51.0)])
def test_kneel_endpoint(start, end, models):
    result = step(scrimmage(start), "kneel", "balanced_zone", np.random.default_rng(5),
                  kernel=None, models=models)
    assert result.state.yardline_100 == end
    assert result.state.phase == "scrimmage"


@pytest.mark.parametrize("start", [99.0, 99.25, 99.75])
def test_kneel_at_own_goal_line_is_safety(start, models):
    result = step(scrimmage(start), "kneel", "balanced_zone", np.random.default_rng(5),
                  kernel=None, models=models)
    assert result.info["event"] == "safety"
    assert result.state.scores == {"A": 0, "B": 2}
    assert (result.state.phase, result.state.offense, result.state.yardline_100) == ("free_kick", "A", 80.0)


def test_kneel_spike_and_clock(models):
    rng = np.random.default_rng(5)
    kneel = step(scrimmage(70.0), "kneel", "balanced_zone", rng, kernel=None, models=models)
    assert (kneel.state.offense, kneel.state.down, kneel.state.yards_to_go) == ("A", 2, 11.0)
    assert (kneel.state.yardline_100, kneel.state.clock_restart) == (71.0, "running")
    assert kneel.elapsed_seconds == 0.75 and kneel.state.seconds_remaining == 899.25
    spike = step(scrimmage(70.0), "spike", "balanced_zone", rng, kernel=None, models=models)
    assert (spike.state.offense, spike.state.down, spike.state.yards_to_go) == ("A", 2, 10.0)
    assert (spike.state.yardline_100, spike.state.clock_restart) == (70.0, "snap")
    assert spike.elapsed_seconds == 0.567 and spike.state.seconds_remaining == pytest.approx(899.433)
    ran = models.clock.advance(replace(kneel.state, seconds_remaining=20.0), ClockDecision("drain"), rng)
    assert ran.state.phase == "period_end" and ran.state.resume_phase == "scrimmage"


@pytest.mark.parametrize(("action", "receiver_yardline"), [("kneel", 29.0), ("spike", 30.0)])
def test_kneel_and_spike_turn_over_on_fourth_down(models, action, receiver_yardline):
    state = scrimmage(70.0, down=4, seconds_remaining=0.5)
    result = step(state, action, "", np.random.default_rng(1), kernel=None, models=models)
    assert result.elapsed_seconds == 0.5 and result.state.seconds_remaining == 0.0
    assert (result.state.phase, result.state.resume_phase, result.state.clock_restart) == (
        "period_end", "scrimmage", "snap",
    )
    assert (result.state.offense, result.state.down, result.state.yardline_100) == ("B", 1, receiver_yardline)


@pytest.mark.parametrize("down", [1, 2, 3])
@pytest.mark.parametrize("made", [True, False])
def test_early_field_goal(models, monkeypatch, down, made):
    def predict(model, distance, *, quarter, quarter_seconds_remaining, game_date):
        assert (distance, quarter, quarter_seconds_remaining, game_date) == (48.0, 2, 10.0, models.game_date)
        return float(made)

    monkeypatch.setattr(type(models.field_goal), "predict_proba", predict)
    state = scrimmage(30.0, down=down, quarter=2, seconds_remaining=10.0)
    result = step(state, "field_goal", "", np.random.default_rng(1), kernel=None, models=models)
    assert result.elapsed_seconds == 4.0 and result.state.seconds_remaining == 6.0
    assert (result.state.down, result.state.clock_restart) == (1, "snap")
    if made:
        assert (result.state.offense, result.state.phase, result.state.offense_score) == ("A", "kickoff", 3)
    else:
        assert (result.state.offense, result.state.phase, result.state.yardline_100) == ("B", "scrimmage", 63.0)


@pytest.mark.parametrize(("caller", "offense_left", "defense_left"), [("offense", 1, 2), ("defense", 2, 1)])
@pytest.mark.parametrize(("restart", "elapsed"), [("running", 2.0), ("ready", 2.0), ("snap", 0.0)])
def test_explicit_timeout(models, monkeypatch, caller, offense_left, defense_left, restart, elapsed):
    monkeypatch.setattr(BetweenPlayClock, "delay_table", lambda *_: np.full(100, 2.0))
    state = scrimmage(35.0, down=3, yards_to_go=4.0, quarter=4, seconds_remaining=30.0,
                      clock_restart=restart, offense_timeouts=2, defense_timeouts=2)
    result = step(state, f"timeout_{caller}", "", np.random.default_rng(1), kernel=None, models=models)
    assert result.info["event"] == "timeout" and result.info["timeout"] == caller
    assert result.elapsed_seconds == 0.0 and result.info["runoff_seconds"] == elapsed
    assert result.state == replace(state, clock_restart="snap", seconds_remaining=30.0 - elapsed,
                                   offense_timeouts=offense_left, defense_timeouts=defense_left)


def test_explicit_timeout_requires_an_available_timeout(models):
    state = scrimmage(offense_timeouts=0)
    with pytest.raises(ValueError, match="offense has no timeouts left"):
        step(state, "timeout_offense", "", np.random.default_rng(1), kernel=None, models=models)


def test_drive_directs_timeout_choices_to_clock_policy(models):
    with pytest.raises(ValueError, match="Choose drive timeouts through clock_policy"):
        simulate_drive(scrimmage(), lambda *_: ("timeout_defense", ""), np.random.default_rng(1),
                       kernel=None, models=models)


@pytest.mark.parametrize("rules", ["traditional", "dynamic_2024"])
@pytest.mark.parametrize(("possession", "team", "yardline"), [("kicking", "A", 54), ("receiving", "B", 46)])
def test_onside_kick(models, monkeypatch, rules, possession, team, yardline):
    def sample(*, rng, quarter_seconds_remaining, kick_type, rules, kick_from_own_yard, game_date):
        assert (kick_type, rules, kick_from_own_yard, game_date) == ("onside", expected_rules, 35.0, models.game_date)
        assert quarter_seconds_remaining == 15
        return KickoffTransition(KickoffEndpoint("possession", possession, yardline), 3, 12, False)

    expected_rules = rules
    monkeypatch.setattr(models.kickoff, "sample_transition", sample)
    state = GameState("A", "B", 65.0, phase="kickoff", quarter=4, seconds_remaining=15.0, defense_score=7)
    result = step(state, "onside_kick", "", np.random.default_rng(1),
                  kernel=None, models=replace(models, kickoff_rules=rules))
    assert (result.state.phase, result.state.offense, result.state.down) == ("scrimmage", team, 1)
    assert result.state.yardline_100 == yardline and result.state.clock_restart == "snap"
    assert result.elapsed_seconds == 3 and result.state.seconds_remaining == 12


@needs_data
def test_thousand_drives_from_own_25(kernel, models):
    rng = np.random.default_rng(6)
    results = Counter()
    for _ in range(1000):
        drive = simulate_drive(scrimmage(75.0), baseline_policy, rng, kernel=kernel, models=models)
        assert drive.result in DRIVE_RESULTS and drive.plays >= 1
        results[drive.result] += 1
    rates = {k: v / 1000 for k, v in results.items()}
    assert 0.08 < rates["touchdown"] < 0.40
    assert 0.06 < rates["field_goal"] < 0.30
    assert 0.25 < rates["punt"] < 0.65
    assert 0.05 < rates["turnover"] < 0.20


@pytest.mark.parametrize(("family", "expected_offense"),
                         [("defense_holding_5", "A"), ("intentional_grounding", "B")])
def test_live_foul_event_metadata_and_drive_classification(family, expected_offense):
    from types import SimpleNamespace

    from football_transition.core.rules import TransitionOutcome
    from football_transition.penalty.rules import LIVE_FOULS

    class Kernel:
        def sample(self, *args):
            return TransitionOutcome("interception", 10), 3.0

    class Penalty:
        def __init__(self, family):
            self.foul = LIVE_FOULS[family]

        def sample(self, state, call=None, **kwargs):
            return self.foul if call else None

    rng = np.random.default_rng(42)
    kernel = Kernel()
    state = scrimmage(40, down=4, yards_to_go=4)
    models = SimpleNamespace(penalty=Penalty(family), clock=BetweenPlayClock.load())
    result = step(state, "short", "balanced_zone", rng, kernel=kernel, models=models)
    assert result.info["accepted"] is True
    assert result.info["sampled_event"] == "interception"
    assert result.info["event"] == "penalty"
    assert result.state.offense == expected_offense
    if expected_offense == "B":
        drive = simulate_drive(state, lambda *_: ("short", "balanced_zone"), rng,
                               kernel=kernel, models=models)
        assert (drive.result, drive.detail) == ("downs", "downs")


@pytest.mark.parametrize("family", ["defense_holding_5", "offense_holding_10"])
def test_last_second_flag_leaves_sampled_event_standing(family):
    from types import SimpleNamespace

    from football_transition.core.rules import TransitionOutcome
    from football_transition.penalty.rules import LIVE_FOULS

    class Kernel:
        def sample(self, *args):
            return TransitionOutcome("interception", 10), 3.0

    class Penalty:
        def sample(self, state, call=None, **kwargs):
            return LIVE_FOULS[family] if call else None

    result = step(scrimmage(40, seconds_remaining=3), "short", "balanced_zone",
                  np.random.default_rng(42), kernel=Kernel(), models=SimpleNamespace(penalty=Penalty()))
    assert result.info["foul_unadministered"] == family
    assert result.info["event"] == "interception"
    assert result.state.offense == "B"


@pytest.mark.parametrize(("quarter", "seconds", "event", "family", "accepted", "restart"), [
    (1, 500, "normal", "offense_holding_10", True, "ready"),
    (1, 500, "incomplete", "offense_holding_10", True, "snap"),
    (1, 500, "normal", "defense_holding_5", False, "ready"),
    (4, 250, "normal", "offense_holding_10", True, "snap"),
    (2, 123, "normal", "offense_holding_10", True, "snap"),
])
def test_live_flag_restart(quarter, seconds, event, family, accepted, restart):
    from types import SimpleNamespace

    from football_transition.core.rules import TransitionOutcome
    from football_transition.penalty.rules import LIVE_FOULS

    rng = np.random.default_rng(0)
    state = scrimmage(60, quarter=quarter, seconds_remaining=seconds)
    outcome = TransitionOutcome(event, 15 if event == "normal" else 0)
    kernel = SimpleNamespace(sample=lambda *_: (outcome, 4.0))
    penalty = SimpleNamespace(sample=lambda _, call=None, **kw: LIVE_FOULS[family] if call else None)
    clock = BetweenPlayClock.load()
    result = step(state, "short", "balanced_zone", rng, kernel=kernel, models=SimpleNamespace(penalty=penalty))
    assert result.info["accepted"] is accepted
    assert result.state.clock_restart == restart
    assert result.elapsed_seconds == 4 and result.state.seconds_remaining == seconds - 4
    advanced = clock.advance(result.state, ClockDecision(), rng)
    assert advanced.state.clock_restart == "snap"
    if restart == "ready":
        assert 0 < advanced.runoff_seconds <= (25 if accepted else 40)
    else:
        assert advanced.runoff_seconds == 0


@pytest.mark.parametrize(("quarter", "seconds", "prior_restart", "side", "expected"), [
    (1, 600, "running", "offense", "ready"),
    (1, 600, "snap", "offense", "snap"),
    (4, 600, "running", "offense", "snap"),
    (2, 110, "running", "defense", "ready"),
    (4, 110, "running", "defense", "ready"),
    (4, 110, "snap", "defense", "snap"),
    (4, 270, "running", "defense", "snap"),
])
def test_presnap_whistle_restart(quarter, seconds, prior_restart, side, expected):
    from types import SimpleNamespace

    from football_transition.penalty.rules import PRESNAP_FOULS

    rng = np.random.default_rng(0)
    clock = BetweenPlayClock.load()
    dead = scrimmage(60, quarter=quarter, seconds_remaining=seconds, clock_restart=prior_restart)
    before = clock.advance(dead, ClockDecision(), rng).state
    penalty = SimpleNamespace(sample=lambda *a, **kw: PRESNAP_FOULS[f"{side}_presnap_5"])
    result = step(before, "run", "balanced_zone", rng, kernel=None, models=SimpleNamespace(penalty=penalty))
    assert result.elapsed_seconds == 0 and result.state.seconds_remaining == before.seconds_remaining
    assert result.state.clock_restart == expected
