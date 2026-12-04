"""Possession simulator and a trivial baseline policy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from football_transition.core.rules import GameState, advance_period

from .kernel import ScrimmageKernel
from .step import Models, step

# Mean call allocations (p_*) over data/dataset/scrimmage.parquet, 2021–2025.
OFFENSE_CALL_FREQUENCY = {"run": 0.403, "screen": 0.045, "short": 0.361, "deep": 0.191}
DEFENSE_CALL_FREQUENCY = {"prevent": 0.008, "aggressive": 0.353, "balanced_man": 0.142, "balanced_zone": 0.497}
# PLACEHOLDER for the separate between-play clock model: seconds of dead-ball
# runoff after a play that leaves the clock running (or restarting on the ready signal).
BETWEEN_PLAY_RUNOFF = 30.0

Policy = Callable[[GameState, np.random.Generator], tuple[str, str]]
DRIVE_RESULTS = ("touchdown", "field_goal", "punt", "turnover", "downs", "other")


def _draw(frequency: dict[str, float], rng: np.random.Generator) -> str:
    calls = list(frequency)
    p = np.asarray(list(frequency.values()))
    return calls[int(rng.choice(len(calls), p=p / p.sum()))]


def baseline_policy(state: GameState, rng: np.random.Generator) -> tuple[str, str]:
    """4th down: FG inside the 35, go on 4th & 1 between the 36 and midfield-plus-10, else punt."""
    defense = _draw(DEFENSE_CALL_FREQUENCY, rng)
    if state.phase == "try":
        return "extra_point", defense
    if state.phase in {"kickoff", "free_kick"}:
        return "kickoff", defense
    if state.down == 4:
        if state.yardline_100 <= 35:
            return "field_goal", defense
        if not (state.yards_to_go <= 1 and state.yardline_100 <= 60):
            return "punt", defense
    return _draw(OFFENSE_CALL_FREQUENCY, rng), defense


def runoff(state: GameState, seconds: float = BETWEEN_PLAY_RUNOFF) -> GameState:
    """Placeholder between-play clock: deduct ``seconds`` unless the clock waits for the snap."""
    if state.phase != "scrimmage" or state.clock_restart == "snap":
        return state
    remaining = max(state.seconds_remaining - seconds, 0.0)
    if remaining == 0:
        return replace(state, seconds_remaining=0.0, phase="period_end", resume_phase="scrimmage")
    return replace(state, seconds_remaining=remaining)


@dataclass(frozen=True)
class DriveResult:
    result: str  # one of DRIVE_RESULTS
    detail: str  # finer label, e.g. missed_field_goal, opp_touchdown, end_of_half, safety
    plays: int
    state: GameState  # state after the terminating play (before any try/kickoff)
    live_seconds: float
    runoff_seconds: float


def _classify(before: GameState, after: GameState, action: str, event: str) -> tuple[str, str] | None:
    scored = after.scores != before.scores
    if action == "punt":
        # A retained muff continues this possession; use its eventual result in
        # the nflverse comparison instead of labeling the attempted punt.
        if scored or after.offense != before.offense or (
            after.phase not in {"scrimmage", "period_end"}
        ):
            return "punt", "punt"
        return None
    if action == "field_goal":
        made = after.scores[before.offense] > before.offense_score
        return ("field_goal", "field_goal") if made else ("other", "missed_field_goal")
    if scored:
        if after.scores[before.offense] - before.offense_score == 6:
            return "touchdown", "touchdown"
        if event == "defense_td":
            return "turnover", "opp_touchdown"
        return "other", "safety"
    if after.offense != before.offense:
        if event in {"interception", "fumble_lost"}:
            return "turnover", event
        return "downs", "downs"
    return None


def simulate_drive(
    state: GameState,
    policy: Policy,
    rng: np.random.Generator,
    *,
    kernel: ScrimmageKernel,
    models: Models,
    between_play_runoff: float = BETWEEN_PLAY_RUNOFF,
    max_plays: int = 200,
) -> DriveResult:
    """Step a scrimmage possession until a score, possession change or end of half.

    Q1/Q3 period ends are advanced in place; Q2/Q4 ends finish the drive.
    """
    if state.phase != "scrimmage":
        raise ValueError("simulate_drive starts from a scrimmage state")
    live = runoff_total = 0.0
    for plays in range(1, max_plays + 1):
        action, defense_call = policy(state, rng)
        result = step(state, action, defense_call, rng, kernel=kernel, models=models)
        after = result.state
        live += result.elapsed_seconds
        label = _classify(state, after, action, result.info["event"])
        if label is not None:
            return DriveResult(*label, plays, after, live, runoff_total)
        ran = runoff(after, between_play_runoff)
        runoff_total += after.seconds_remaining - ran.seconds_remaining
        state = ran
        if state.phase == "period_end":
            if state.quarter in {2, 4}:
                return DriveResult("other", "end_of_half", plays, state, live, runoff_total)
            state = advance_period(state)
    raise RuntimeError(f"Drive did not finish within {max_plays} plays")
