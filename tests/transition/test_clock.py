from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from football_transition.core.rules import GameState, TransitionOutcome, advance_period, apply_outcome
from football_transition.transition.clock import (
    CALLERS,
    LEVELS,
    SCORES,
    TEMPOS,
    WINDOWS,
    BetweenPlayClock,
    ClockDecision,
    EmpiricalClockPolicy,
    clock_window,
    km_quantiles,
)

RUNOFF = {"hurry": 15.0, "normal": 35.0, "drain": 39.0}


def flat(value: float) -> np.ndarray:
    return np.full(len(LEVELS), value)


@pytest.fixture
def clock() -> BetweenPlayClock:
    runoff = {f"{restart}|{tempo}|any": flat(seconds - (4.0 if restart == "ready" else 0.0))
              for restart in ("running", "ready") for tempo, seconds in RUNOFF.items()}
    delay = {"running|offense|any": flat(2.0), "running|defense|any": flat(1.0)}
    mix = {f"{w}|{s}": np.array([0.0, 1.0, 0.0]) for w in WINDOWS for s in SCORES}
    rates = {f"{r}|{w}|{s}|{c}": 0.0 for r in ("running", "ready", "snap") for w in WINDOWS for s in SCORES
             for c in CALLERS}
    return BetweenPlayClock(runoff, delay, mix, rates)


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


def test_two_minute_warning_comes_before_a_later_timeout(clock):
    result = advance(clock, dead_ball(4, 121.0), timeout="defense")
    assert result.info["clock_event"] == "two_minute_warning"
    assert result.state.seconds_remaining == 120.0 and result.state.defense_timeouts == 3


def test_timeout_requires_one_left(clock):
    with pytest.raises(ValueError, match="no timeouts"):
        advance(clock, dead_ball(4, 100.0, offense_timeouts=0), timeout="offense")


@pytest.mark.parametrize("quarter", [2, 4])
def test_running_out_the_clock_ends_the_period(clock, quarter):
    result = advance(clock, dead_ball(quarter, 30.0), "drain")
    assert result.state.phase == "period_end" and result.state.resume_phase == "scrimmage"
    assert result.state.seconds_remaining == 0 and result.runoff_seconds == 30.0
    # Too late for the timeout: time expires first, and none is charged.
    late = advance(clock, dead_ball(quarter, 0.5), timeout="defense")
    assert late.state.phase == "period_end" and late.state.defense_timeouts == 3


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


def test_clock_windows():
    cases = ((2, 120), (2, 160), (2, 161), (4, 120), (4, 300), (4, 301), (3, 60))
    assert [clock_window(q, s) for q, s in cases] == [
        "q2_final_2m", "q2_pre_warning", "other", "q4_final_2m", "q4_2m_to_5m", "other", "other"]


def test_fit_pools_small_cells_and_shrinks_rates():
    rng = np.random.default_rng(1)
    n = 400
    events = pd.DataFrame({
        "restart": "running", "kind": "snap", "tempo": np.repeat(["hurry", "normal", "drain"], [100, 200, 100]),
        "runoff": rng.uniform(10, 40, n), "delay": np.nan, "caller": None, "late": rng.random(n) < 0.1,
        "window": "other", "score": "tied", "offense_timeouts": 3, "defense_timeouts": 3})
    events.loc[100:129, ["kind", "delay", "caller"]] = ["timeout", 1.0, "defense"]
    events.loc[130:159, ["kind", "delay", "caller"]] = ["timeout", 2.0, "offense"]
    with pytest.raises(ValueError, match="fallback"):
        BetweenPlayClock.fit(events[events.tempo != "drain"])
    model = BetweenPlayClock.fit(events)
    assert "running|normal|any" in model.runoff and "running|normal|late" not in model.runoff
    assert np.array_equal(model.runoff_table("running", "normal", True), model.runoff["running|normal|any"])
    mix = model.tempo_mix["q4_final_2m|lead"]
    assert mix[TEMPOS.index("normal")] == 0 and mix.sum() == pytest.approx(1)
    assert model.timeout_rate["running|other|tied|defense"] == pytest.approx(30 / n)
    assert model.timeout_rate["running|q2_final_2m|tied|defense"] == pytest.approx(30 / n)


# -------------------------------------------------------------- shipped artifact


@pytest.fixture(scope="module")
def fitted() -> BetweenPlayClock:
    return BetweenPlayClock.load()


def median(table: np.ndarray) -> float:
    return float(np.interp(0.5, LEVELS, table))


def test_fitted_runoff_orders_tempos(fitted):
    for late in (False, True):
        hurry, normal, drain = (median(fitted.runoff_table("running", t, late)) for t in TEMPOS)
        assert 8 < hurry < normal < drain <= 41
    assert median(fitted.runoff_table("ready", "normal", False)) < median(fitted.runoff_table("running", "normal",
                                                                                                  False))
    assert median(fitted.delay_table("running", "defense", True)) < 3


def test_empirical_policy_drains_when_leading_late_and_respects_timeouts(fitted):
    policy, rng = EmpiricalClockPolicy(fitted), np.random.default_rng(3)
    leading = dead_ball(4, 100.0, offense_score=21, defense_score=17)
    tempos = [policy(leading, rng).tempo for _ in range(400)]
    assert tempos.count("drain") > 380
    trailing = replace(leading, offense_score=10)
    assert sum(policy(trailing, rng).tempo == "hurry" for _ in range(400)) > 240
    broke = replace(leading, offense_timeouts=0, defense_timeouts=0)
    assert all(policy(broke, rng).timeout is None for _ in range(400))
    calls = [policy(leading, rng).timeout for _ in range(2000)]
    assert 0.4 < calls.count("defense") / len(calls) < 0.8  # trailing defense stops the clock


def test_km_quantiles_account_for_censoring():
    times = np.arange(1.0, 101.0)
    uncensored = km_quantiles(times, np.zeros(100, bool))
    assert uncensored[0] == 1.0 and uncensored[-1] == 100.0
    # The longest half is only known to exceed 50 s: those runoffs stay in the upper half.
    censored = km_quantiles(np.minimum(times, 50.0), times > 50)
    assert np.allclose(censored[LEVELS < 0.49], uncensored[LEVELS < 0.49])
    assert (censored[LEVELS > 0.5] == 50.0).all()
    assert np.quantile(np.minimum(times, 50.0)[times <= 50], 0.75) < censored[np.searchsorted(LEVELS, 0.75)]
