"""Adapters from the kicking models' endpoints to rules-engine ``TransitionOutcome``s.

``apply_outcome`` wants a gain in the kicking team's coordinates such that,
for a change of possession, the receiving team ends at
``100 - (state.yardline_100 - gain)``. The kicking models instead report
``yardline_100`` for the *next possessing* team and signed points from the
kicking team's perspective. Each adapter returns ``(outcome, live_seconds)``.

Rules-engine gap: a safety *scored by* the kicking team (the receiver is
downed in its own end zone, points ``+2``) cannot be expressed, because
``apply_outcome``'s ``safety`` event always credits the acting team's
opponent and makes the acting team free-kick. Those endpoints raise
``UnsupportedTransitionError``; ``step`` administers them explicitly.
"""

from __future__ import annotations

from football_transition.core.rules import GameState, TransitionOutcome, UnsupportedTransitionError
from football_transition.kicking import KickoffTransition, PuntTransition

# Median game-clock consumption of penalty-free FG attempts whose next record
# is in the same quarter, 2021–2025 PBP (n=5,577; made 4 s, missed 4 s, blocked 6 s).
FIELD_GOAL_SECONDS = 4.0
# The punt/kickoff models return no timing for blocked kicks and rare scoring
# cells. This fallback (the blocked-FG median above) is flagged in step's info.
KICK_TIMING_FALLBACK_SECONDS = 6.0
# Snap-to-goal distance added to yards-to-goal, as in the field-goal model.
FIELD_GOAL_DISTANCE_ADD = 18.0
# The kick is spotted ~7 yards behind the line of scrimmage.
FIELD_GOAL_HOLD_DEPTH = 7.0


def _kick_score(state: GameState, points: int) -> TransitionOutcome:
    if points == 6:
        return TransitionOutcome("offense_td", state.yardline_100)
    if points == -6:
        return TransitionOutcome("defense_td", 0.0, possession_changed=True)
    if points == -2:
        return TransitionOutcome("safety", state.yardline_100 - 100.0)
    raise UnsupportedTransitionError(
        f"apply_outcome cannot credit {points:+d} points to the kicking team on a kick"
    )


def _receiving(state: GameState, receiving_yardline: float, event: str = "normal") -> TransitionOutcome:
    # Receiver's yards-to-goal R ⇒ kicking-team endpoint 100 - R.
    return TransitionOutcome(event, state.yardline_100 - (100.0 - receiving_yardline), possession_changed=True)


def _seconds(state: GameState, seconds: float | None) -> float:
    value = KICK_TIMING_FALLBACK_SECONDS if seconds is None else float(seconds)
    return min(value, state.seconds_remaining)


def punt_outcome(state: GameState, punt: PuntTransition) -> tuple[TransitionOutcome, float]:
    """Map a sampled ``PuntTransition`` (unclamped clock) to rules-engine input.

    Kicking-team recoveries: a muff or return fumble gives the punting team a
    new series (NFL Rule 9); a blocked punt the kicking team recovers keeps
    the ordinary down progression, so a short 4th-down block turns it over.
    """
    seconds = _seconds(state, punt.game_clock_seconds)
    if punt.points:
        return _kick_score(state, punt.points), seconds
    if punt.possession == "receiving":
        event = "kick_blocked" if punt.outcome == "blocked" else "normal"
        return _receiving(state, punt.yardline_100, event), seconds
    gain = state.yardline_100 - punt.yardline_100
    return (TransitionOutcome("kick_recovered", gain, possession_changed=False,
                              new_series=punt.outcome != "blocked"), seconds)


def kickoff_outcome(state: GameState, kick: KickoffTransition) -> tuple[TransitionOutcome, float]:
    """Map a sampled ``KickoffTransition``; the kick line is ``100 - state.yardline_100``."""
    endpoint = kick.endpoint
    seconds = _seconds(state, kick.game_clock_seconds)
    if endpoint.kicking_points:
        return _kick_score(state, endpoint.kicking_points), seconds
    if endpoint.possession == "receiving":
        return _receiving(state, endpoint.yardline_100), seconds
    return TransitionOutcome("kick_recovered", state.yardline_100 - endpoint.yardline_100,
                             possession_changed=False), seconds


def field_goal_distance(state: GameState) -> float:
    return state.yardline_100 + FIELD_GOAL_DISTANCE_ADD


def field_goal_outcome(state: GameState, made: bool) -> tuple[TransitionOutcome, float]:
    """Make → ``kick_made``. Miss/block → opponent ball at the spot of the kick, or its 20 if inside the 20.

    The field-goal model counts blocks as misses, so blocked-kick returns and
    defensive scores are not represented.
    """
    seconds = min(FIELD_GOAL_SECONDS, state.seconds_remaining)
    if made:
        return TransitionOutcome("kick_made", 0.0), seconds
    spot = min(max(state.yardline_100 + FIELD_GOAL_HOLD_DEPTH, 20.0), 99.0)
    return TransitionOutcome("kick_missed", state.yardline_100 - spot, possession_changed=True), seconds
