"""Explicit NFL rule adapter around a state-independent play-outcome kernel.

Only :func:`model_features` feeds a learned model. Down, distance, score and
clock belong to this rules layer. Timing and difficult penalty administration
must be supplied explicitly rather than inferred from the next recorded snap.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

Phase = Literal["scrimmage", "try", "kickoff", "free_kick", "period_end", "final"]
ClockRestart = Literal["running", "ready", "snap"]
ClockContext = Literal[
    "running_at_snap", "accepted_presnap", "accepted_live", "declined_live", "late_defensive_presnap",
]
SCRIMMAGE_ACTIONS = frozenset({"run", "dropback", "kneel", "spike", "punt", "field_goal"})
TRY_ACTIONS = frozenset({"extra_point", "two_point_run", "two_point_pass"})


class UnsupportedTransitionError(ValueError):
    """The caller must resolve an unsupported NFL rule before continuing."""


@dataclass(frozen=True)
class GameState:
    """Dead-ball/snap state, with field position relative to the acting team.

    ``offense`` means the team choosing the next action; on a kickoff it is
    the kicking team. Scores always follow their named teams when possession
    changes. ``seconds_remaining`` is the clock *within* ``quarter``.
    Timeout counts follow their teams too; each team gets three per half.
    """

    offense: str
    defense: str
    yardline_100: float
    down: int = 1
    yards_to_go: float = 10.0
    offense_score: int = 0
    defense_score: int = 0
    quarter: int = 1
    seconds_remaining: float = 900.0
    phase: Phase = "scrimmage"
    clock_restart: ClockRestart = "snap"
    resume_phase: Phase | None = None
    offense_timeouts: int = 3
    defense_timeouts: int = 3
    # Temporary context carried from clock advance to a possible pre-snap whistle,
    # or from a ready-for-play penalty dead ball to the following clock advance.
    clock_context: ClockContext | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not self.offense or not self.defense or self.offense == self.defense:
            raise ValueError("Two distinct team identifiers are required")
        if not math.isfinite(self.yardline_100) or not 0 < self.yardline_100 < 100:
            raise ValueError("yardline_100 must be strictly between the goal lines")
        if self.down not in {1, 2, 3, 4}:
            raise ValueError("down must be 1..4")
        if not math.isfinite(self.yards_to_go) or self.yards_to_go <= 0:
            raise ValueError("yards_to_go must be positive")
        if self.offense_score < 0 or self.defense_score < 0:
            raise ValueError("Scores must be nonnegative")
        if self.quarter not in {1, 2, 3, 4}:
            raise UnsupportedTransitionError("This adapter covers regulation; supply an overtime rules layer")
        if not math.isfinite(self.seconds_remaining) or not 0 <= self.seconds_remaining <= 900:
            raise ValueError("seconds_remaining is the quarter clock, from 0 to 900")
        if self.phase not in {"scrimmage", "try", "kickoff", "free_kick", "period_end", "final"}:
            raise ValueError(f"Unknown phase: {self.phase}")
        if self.clock_restart not in {"running", "ready", "snap"}:
            raise ValueError(f"Unknown clock restart: {self.clock_restart}")
        if not {self.offense_timeouts, self.defense_timeouts} <= {0, 1, 2, 3}:
            raise ValueError("Each team has 0..3 timeouts")

    @property
    def scores(self) -> dict[str, int]:
        return {self.offense: self.offense_score, self.defense: self.defense_score}


@dataclass(frozen=True)
class PenaltyEnforcement:
    """An already adjudicated, accepted penalty, including any live-ball gain.

    The model's ``gain`` is the net enforced displacement. These additional
    decisions cannot be reconstructed safely from a single generic PBP flag.
    Compound penalties, clock runoffs and untimed extensions require their own
    administration before calling this adapter.
    """

    replay_down: bool
    automatic_first_down: bool = False
    loss_of_down: bool = False

    def __post_init__(self) -> None:
        if self.replay_down and (self.automatic_first_down or self.loss_of_down):
            raise ValueError("A replay cannot also award a first down or charge a down")
        if self.automatic_first_down and self.loss_of_down:
            raise ValueError("Conflicting penalty down administration")


@dataclass(frozen=True)
class TransitionOutcome:
    """A sampled mechanism and net gain in the original actor's coordinates.

    For a change of possession, ``gain`` includes the return and locates the
    new offense's ball: ``100 - (old_yardline_100 - gain)``. It must exclude
    turnover on downs, which is derived here from down and distance.
    """

    event: str
    gain: float
    out_of_bounds: bool = False
    possession_changed: bool | None = None
    penalty: PenaltyEnforcement | None = None
    new_series: bool | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.gain):
            raise ValueError("gain must be finite")

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> TransitionOutcome:
        """Read the prepared donor payload; do not guess penalty enforcement."""
        changed = record.get("possession_changed")
        return cls(
            event=str(record["event"]),
            gain=float(record["gain"]),
            out_of_bounds=bool(record.get("out_of_bounds", False)),
            possession_changed=None if changed is None else bool(changed),
        )


def _validate_action(state: GameState, action: str) -> None:
    if state.phase == "scrimmage":
        valid = SCRIMMAGE_ACTIONS
    elif state.phase == "try":
        valid = TRY_ACTIONS
    elif state.phase in {"kickoff", "free_kick"}:
        valid = frozenset({"kickoff"})
    else:
        raise UnsupportedTransitionError(f"Resolve phase {state.phase!r} before selecting another play")
    if action not in valid:
        raise ValueError(f"Action {action!r} is unavailable in phase {state.phase!r}")


def model_features(state: GameState, action: str) -> dict[str, str | float]:
    """The complete predictor allowlist; strategic state never reaches a model."""
    _validate_action(state, action)
    # A PAT kick is snapped at the 15; a two-point try is snapped at the 2.
    yardline = 15.0 if action == "extra_point" else state.yardline_100
    return {"action": action, "yardline_100": yardline}


def _switch(state: GameState, yardline: float) -> GameState:
    return replace(
        state,
        offense=state.defense,
        defense=state.offense,
        offense_score=state.defense_score,
        defense_score=state.offense_score,
        offense_timeouts=state.defense_timeouts,
        defense_timeouts=state.offense_timeouts,
        yardline_100=yardline,
        down=1,
        yards_to_go=min(10.0, yardline),
        phase="scrimmage",
        clock_restart="snap",
    )


def _new_series(state: GameState, yardline: float) -> GameState:
    return replace(state, yardline_100=yardline, down=1, yards_to_go=min(10.0, yardline))


def _score(state: GameState, *, offense: int = 0, defense: int = 0) -> GameState:
    return replace(
        state,
        offense_score=state.offense_score + offense,
        defense_score=state.defense_score + defense,
    )


def _kickoff(state: GameState, *, free: bool = False) -> GameState:
    return replace(
        state,
        phase="free_kick" if free else "kickoff",
        yardline_100=80.0 if free else 65.0,
        down=1,
        yards_to_go=10.0,
        clock_restart="snap",
    )


def _end_period(state: GameState) -> GameState:
    # A TD at 0:00 can still require an untimed try. Its subsequent result
    # passes through here again, ending the period after the try.
    if state.seconds_remaining == 0 and state.phase != "try":
        return replace(state, phase="period_end", resume_phase=state.phase, clock_restart="snap")
    return state


def _end_position(state: GameState, outcome: TransitionOutcome) -> float:
    position = state.yardline_100 - outcome.gain
    if not 0 < position < 100:
        raise ValueError(
            "A non-scoring outcome must finish between the goal lines; "
            "condition the sampler on legal field geometry instead of clipping silently"
        )
    return position


def _ordinary_down(state: GameState, position: float, gain: float) -> GameState:
    if gain >= state.yards_to_go:
        return _new_series(state, position)
    if state.down == 4:
        return _switch(state, 100.0 - position)
    return replace(state, yardline_100=position, down=state.down + 1, yards_to_go=state.yards_to_go - gain)


def apply_outcome(
    state: GameState,
    action: str,
    outcome: TransitionOutcome,
    *,
    elapsed_seconds: float,
) -> GameState:
    """Apply a play's outcome and explicitly supplied *live-play* elapsed time.

    Between-play runoff/timeouts are controller/timing-layer decisions. Raw PBP
    start-to-next-start gaps are not a valid substitute for live-play duration.
    The adapter does not guess rare penalty, safety-on-try or overtime rules.
    """
    _validate_action(state, action)
    if not math.isfinite(elapsed_seconds) or not 0 <= elapsed_seconds <= state.seconds_remaining:
        raise ValueError("elapsed_seconds must be finite and within the remaining quarter clock")
    if state.phase == "try" and elapsed_seconds != 0:
        raise ValueError("NFL tries do not consume game-clock time")
    if state.seconds_remaining == 0 and state.phase != "try":
        raise UnsupportedTransitionError("The period has ended; call advance_period")
    current = replace(state, seconds_remaining=state.seconds_remaining - elapsed_seconds, resume_phase=None,
                      clock_context=None)
    event = outcome.event

    if event == "penalty":
        if state.phase != "scrimmage" or outcome.penalty is None:
            raise UnsupportedTransitionError("Supply adjudicated PenaltyEnforcement for a scrimmage penalty")
        if current.seconds_remaining == 0:
            raise UnsupportedTransitionError("Resolve possible untimed-down and penalty clock administration")
        enforcement = outcome.penalty
        position = _end_position(state, outcome)
        current = replace(current, clock_restart="snap")
        if enforcement.automatic_first_down:
            current = _new_series(current, position)
        elif enforcement.replay_down:
            distance = state.yards_to_go - outcome.gain
            if distance <= 0:
                raise UnsupportedTransitionError("Penalty crosses the line to gain; supply explicit first-down ruling")
            current = replace(current, yardline_100=position, yards_to_go=distance)
        else:
            current = _ordinary_down(current, position, outcome.gain)
        return _end_period(current)

    if state.phase == "try":
        if action == "extra_point" and event == "kick_made":
            current = _score(current, offense=1)
        elif action in {"two_point_run", "two_point_pass"} and event == "two_point_success":
            current = _score(current, offense=2)
        elif event == "defensive_two_point":
            current = _score(current, defense=2)
        elif (action == "extra_point" and event in {"kick_missed", "kick_blocked"}) or (
            action in {"two_point_run", "two_point_pass"} and event == "two_point_fail"
        ):
            pass
        else:
            raise UnsupportedTransitionError(f"Unsupported try outcome: {action}/{event}")
        return _end_period(_kickoff(current))

    if event == "offense_td":
        current = _score(current, offense=6)
        current = replace(current, phase="try", yardline_100=2.0, down=1, yards_to_go=2.0, clock_restart="snap")
        return current
    if event == "defense_td":
        current = _score(current, defense=6)
        current = _switch(current, 2.0)
        return replace(current, phase="try", yards_to_go=2.0)
    if event == "safety":
        return _end_period(_kickoff(_score(current, defense=2), free=True))

    if action == "field_goal":
        if event == "kick_made":
            return _end_period(_kickoff(_score(current, offense=3)))
        if event not in {"kick_missed", "kick_blocked"}:
            raise UnsupportedTransitionError(f"Unsupported field-goal outcome: {event}")
        if outcome.possession_changed is False:
            raise UnsupportedTransitionError("A retained missed/blocked field goal needs explicit down administration")
        # Enforced displacement includes the spot-of-kick rule or any return.
        return _end_period(_switch(current, 100.0 - _end_position(state, outcome)))

    if action in {"punt", "kickoff"}:
        position = _end_position(state, outcome)
        if event == "kick_recovered":
            if action == "punt" and outcome.new_series is None:
                raise UnsupportedTransitionError("An own-recovered punt needs an explicit new-series ruling")
            if action == "punt" and not outcome.new_series:
                current = _ordinary_down(current, position, outcome.gain)
            else:
                current = _new_series(current, position)
                current = replace(current, phase="scrimmage", clock_restart="snap")
        elif event in {"normal", "kick_blocked"}:
            current = _switch(current, 100.0 - position)
        else:
            raise UnsupportedTransitionError(f"Unsupported kick outcome: {action}/{event}")
        return _end_period(current)

    if event in {"interception", "fumble_lost"}:
        return _end_period(_switch(current, 100.0 - _end_position(state, outcome)))
    if event not in {"normal", "incomplete", "sack"}:
        raise UnsupportedTransitionError(f"Unsupported scrimmage outcome: {event}")
    if event == "incomplete" and (action not in {"dropback", "spike"} or outcome.gain != 0):
        raise ValueError("An incomplete pass must have zero net gain and a passing action")
    if event == "sack" and action not in {"dropback", "spike"}:
        raise ValueError("A sack belongs to an attempted passing action")
    if event == "incomplete":
        restart: ClockRestart = "snap"
    elif outcome.out_of_bounds:
        protected = (state.quarter == 2 and current.seconds_remaining <= 120) or (
            state.quarter == 4 and current.seconds_remaining <= 300
        )
        restart = "snap" if protected else "ready"
    else:
        restart = "running"
    # The two-minute warning stops the clock after a play that runs through 2:00 (Rule 4-3).
    if state.quarter in {2, 4} and state.seconds_remaining > 120 >= current.seconds_remaining:
        restart = "snap"
    current = replace(current, clock_restart=restart)
    return _end_period(_ordinary_down(current, _end_position(state, outcome), outcome.gain))


def advance_period(state: GameState, *, second_half_kicking_team: str | None = None) -> GameState:
    """Administer a completed regulation period; halftime possession is explicit.

    Tied regulation endings require an overtime rules layer. The input remains
    immutable when this or another unsupported administration raises.
    """
    if state.phase != "period_end" or state.seconds_remaining != 0 or state.resume_phase is None:
        raise ValueError("advance_period requires a completed period_end state")
    if state.quarter == 4:
        if state.offense_score == state.defense_score:
            raise UnsupportedTransitionError("A tied regulation game requires an overtime rules layer")
        return replace(state, phase="final", resume_phase=None)
    if state.quarter == 2:
        if second_half_kicking_team not in {state.offense, state.defense}:
            raise ValueError("Supply the scheduled second-half kicking team")
        current = state if second_half_kicking_team == state.offense else _switch(state, 65.0)
        return replace(_kickoff(current), quarter=3, seconds_remaining=900.0, resume_phase=None,
                       offense_timeouts=3, defense_timeouts=3)
    return replace(
        state, quarter=state.quarter + 1, seconds_remaining=900.0, phase=state.resume_phase, resume_phase=None
    )
