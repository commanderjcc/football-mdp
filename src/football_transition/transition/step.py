"""One composed transition: action + defensive call + state -> next dead-ball state.

``step`` returns the next ``GameState`` after the play's *live* game-clock
time. An explicit timeout action delegates between-play time to
``clock.BetweenPlayClock`` (``Models.clock``).

Composition notes and known approximations:

- Scrimmage calls follow ``penalty/README.md``: a pre-snap whistle replaces
  the snap; otherwise the kernel's clean play goes through ``apply_outcome``
  and a live foul is accepted/declined by ``resolve_snap``.
- A live foul on a play that uses the last second of the period is not
  administered (``apply_outcome`` refuses; untimed downs are out of scope).
  The clean result stands and ``info["foul_unadministered"]`` names the foul.
- Punts, field goals, kickoffs, tries, kneels and spikes have no penalties.
- Punt and kickoff models are queried without clock context (the state
  clock can be fractional); their consumption is clamped here instead.
- A safety scored by the kicking team (``+2`` on a punt/kickoff) is outside
  ``apply_outcome``; it is administered here directly and flagged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

import numpy as np

from football_transition.core.rules import GameState, TransitionOutcome, apply_outcome
from football_transition.kicking import FieldGoalModel, KickoffModel, PuntModel
from football_transition.mdp_optimized.weather.nflverse_game_weather import GameWeather
from football_transition.penalty import PenaltyModel, PresnapFoul, resolve_snap

from ..kicking.kickoff import rules_for_date
from .clock import BetweenPlayClock, Caller, ClockDecision
from .kernel import ScrimmageKernel, legal_outcome
from .penalty_clock import after_foul
from .special_teams import (
    KICK_TIMING_FALLBACK_SECONDS,
    field_goal_distance,
    field_goal_outcome,
    kickoff_outcome,
    punt_outcome,
)
from .tries import TryModel

PLAY_CALLS = ("run", "screen", "short", "deep")
SCRIMMAGE_ACTIONS = (*PLAY_CALLS, "punt", "field_goal", "kneel", "spike")
TIMEOUT_ACTIONS: dict[str, Caller] = {"timeout_offense": "offense", "timeout_defense": "defense"}
TRY_ACTIONS = ("extra_point", "two_point")
KICKOFF_ACTIONS = ("kickoff", "onside_kick")
PENALTY_CALL = {"run": "run", "screen": "screen", "short": "short_pass", "deep": "long_pass"}
RULES_ACTION = {"run": "run", "screen": "dropback", "short": "dropback", "deep": "dropback",
                "two_point": "two_point_pass", "onside_kick": "kickoff"}
# Modal clean kneel gain in 2021–24 regular-season regulation PBP (1,417 of 1,643).
KNEEL_GAIN = -1.0
# Median clean snap-to-dead-ball timestamps from 2022–24 (2021 lacks end timestamps).
KNEEL_SECONDS = 0.75  # 1,007 timed kneels
SPIKE_SECONDS = 0.567  # 168 timed spikes


@dataclass
class Models:
    penalty: PenaltyModel
    punt: PuntModel
    kickoff: KickoffModel
    field_goal: FieldGoalModel
    tries: TryModel
    # Defaults to posterior means; replace with ``tries.probabilities(rng)`` per game for UQ.
    try_probabilities: dict[str, float] = field(default_factory=dict)
    game_date: date = date(2025, 9, 7)  # must follow the kicking models' history cutoffs
    weather: GameWeather | None = None
    kickoff_rules: str | None = None
    clock: BetweenPlayClock = field(default_factory=BetweenPlayClock.load)  # dead ball to next snap

    def __post_init__(self) -> None:
        if not self.try_probabilities:
            self.try_probabilities = self.tries.probabilities()

    @classmethod
    def load(cls, **kwargs: Any) -> Models:
        return cls(PenaltyModel.load(), PuntModel.load(), KickoffModel.load(), FieldGoalModel.load(),
                   TryModel.load(), **kwargs)

    def context(self) -> dict[str, Any]:
        return {"game_date": self.game_date} | ({"weather": self.weather} if self.weather else {})


@dataclass(frozen=True)
class StepResult:
    state: GameState
    elapsed_seconds: float  # live-play game-clock seconds only
    info: dict[str, Any]


def _apply(state: GameState, action: str, outcome: TransitionOutcome, seconds: float, **info: Any) -> StepResult:
    rules = RULES_ACTION.get(action, action)
    if rules == "run" and outcome.event in {"incomplete", "sack"}:
        rules = "dropback"  # a run call can still end in a throw or sack (RPO)
    next_state = apply_outcome(state, rules, outcome, elapsed_seconds=seconds)
    return StepResult(next_state, seconds, {"event": outcome.event, "foul": None, **info})


def _kicking_team_safety(state: GameState, seconds: float) -> StepResult:
    """+2 for the kicking team; the receiving team then free-kicks from its 20."""
    after = replace(state, offense=state.defense, defense=state.offense,
                    offense_score=state.defense_score, defense_score=state.offense_score + 2,
                    offense_timeouts=state.defense_timeouts, defense_timeouts=state.offense_timeouts,
                    seconds_remaining=state.seconds_remaining - seconds, phase="free_kick",
                    yardline_100=80.0, down=1, yards_to_go=10.0, clock_restart="snap", resume_phase=None,
                    clock_context=None)
    if after.seconds_remaining == 0:
        after = replace(after, phase="period_end", resume_phase="free_kick")
    return StepResult(after, seconds, {"event": "safety", "foul": None, "rules_gap": "kicking_team_safety"})


def _scrimmage_play(state, action, defense_call, rng, kernel, models, offense_is_home) -> StepResult:
    call = PENALTY_CALL[action]
    foul = models.penalty.sample(state, rng=rng, offense_is_home=offense_is_home)
    if foul is not None:
        assert isinstance(foul, PresnapFoul)
        resolved = resolve_snap(state, call, None, 0, foul)
        return StepResult(after_foul(state, resolved, None, foul), 0.0,
                          {"event": "penalty", "foul": foul.family, "foul_stage": "presnap", "accepted": True})
    outcome, seconds = kernel.sample(state, action, defense_call, rng)
    seconds = min(float(seconds), state.seconds_remaining)
    clean = _apply(state, action, outcome, seconds)
    foul = models.penalty.sample(state, call, rng=rng, defensive_call=defense_call,
                                 offense_is_home=offense_is_home)
    if foul is None:
        return clean
    if seconds >= state.seconds_remaining:
        return replace(clean, info=clean.info | {"foul_unadministered": foul.family})
    resolved = resolve_snap(state, call, clean.state, seconds, foul)
    accepted = resolved is not clean.state
    return StepResult(after_foul(state, resolved, clean.state, foul), seconds, clean.info | {
        "event": "penalty" if accepted else outcome.event, "sampled_event": outcome.event,
        "foul": foul.family, "foul_stage": "live", "accepted": accepted})


def step(
    state: GameState,
    action: str,
    defense_call: str,
    rng: np.random.Generator,
    *,
    kernel: ScrimmageKernel,
    models: Models,
    offense_is_home: bool | None = None,
) -> StepResult:
    """Sample a play or explicitly call ``timeout_offense`` or ``timeout_defense``.

    Choose a timeout from a scrimmage dead-ball state before advancing to the
    next snap. It uses no down or live time. ``info['runoff_seconds']`` gives
    the clock time before the timeout, and ``info['timeout']`` names its caller.
    The state tracks the counts per half. Tracking prior timeouts in the same
    dead-ball interval belongs to the caller.
    """
    if state.phase == "scrimmage":
        if action in TIMEOUT_ACTIONS:
            clock = models.clock.advance(state, ClockDecision(timeout=TIMEOUT_ACTIONS[action]), rng)
            return StepResult(clock.state, 0.0, {
                "event": clock.info["clock_event"], "foul": None,
                "timeout": clock.info["timeout"], "runoff_seconds": clock.runoff_seconds,
            })
        if action in PLAY_CALLS:
            return _scrimmage_play(state, action, defense_call, rng, kernel, models, offense_is_home)
        if action == "punt":
            punt = models.punt.sample(state.yardline_100, rng=rng, **models.context())
            if punt.points == 2:
                return _kicking_team_safety(state, min(KICK_TIMING_FALLBACK_SECONDS, state.seconds_remaining))
            outcome, seconds = punt_outcome(state, punt)
            return _apply(state, action, outcome, seconds, punt_outcome=punt.outcome,
                          timing_fallback=punt.game_clock_seconds is None)
        if action == "field_goal":
            p = models.field_goal.predict_proba(field_goal_distance(state), quarter=state.quarter,
                                                quarter_seconds_remaining=state.seconds_remaining,
                                                **models.context())
            outcome, seconds = field_goal_outcome(state, bool(rng.random() < p))
            return _apply(state, action, outcome, seconds, make_probability=p)
        if action == "kneel":
            return _apply(state, action, legal_outcome(state, "normal", KNEEL_GAIN),
                          min(KNEEL_SECONDS, state.seconds_remaining))
        if action == "spike":
            return _apply(state, action, TransitionOutcome("incomplete", 0.0),
                          min(SPIKE_SECONDS, state.seconds_remaining))
        raise ValueError(f"Action {action!r} is unavailable in phase 'scrimmage'")

    if state.phase == "try":
        if action not in TRY_ACTIONS:
            raise ValueError(f"Action {action!r} is unavailable in phase 'try'")
        success = bool(rng.random() < models.try_probabilities[action])
        if action == "extra_point":
            event = "kick_made" if success else "kick_missed"
        else:
            event = "two_point_success" if success else "two_point_fail"
        return _apply(state, action, TransitionOutcome(event, 0.0), 0.0)

    if state.phase in {"kickoff", "free_kick"}:
        if action not in KICKOFF_ACTIONS:
            raise ValueError(f"Action {action!r} is unavailable in phase {state.phase!r}")
        kick = models.kickoff.sample_transition(
            rng=rng, quarter_seconds_remaining=min(max(1, math.ceil(state.seconds_remaining)), 900),
            kick_type="onside" if action == "onside_kick" else "standard",
            rules=models.kickoff_rules if models.kickoff_rules is not None else rules_for_date(models.game_date),
            kick_from_own_yard=100.0 - state.yardline_100, **models.context(),
        )
        if kick.endpoint.kicking_points == 2:
            return _kicking_team_safety(state, min(KICK_TIMING_FALLBACK_SECONDS, state.seconds_remaining))
        outcome, seconds = kickoff_outcome(state, kick)
        return _apply(state, action, outcome, seconds, kickoff_event=kick.endpoint.event,
                      timing_fallback=kick.game_clock_seconds is None)

    raise ValueError(f"Phase {state.phase!r} has no actions; call advance_period first")
