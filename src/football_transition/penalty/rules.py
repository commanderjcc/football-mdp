"""Single-foul administration for the scrimmage penalty model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from football_transition.core.rules import GameState, PenaltyEnforcement, TransitionOutcome, apply_outcome

Side = Literal["offense", "defense"]
Basis = Literal["previous_spot", "spot", "end_of_play"]


@dataclass(frozen=True)
class Foul:
    family: str
    side: Side
    yards: float
    basis: Basis
    auto_first: bool = False
    loss_of_down: bool = False
    safety: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.yards) or self.yards <= 0:
            raise ValueError("Foul yards must be positive and finite")
        if self.auto_first and self.loss_of_down:
            raise ValueError("Conflicting foul down administration")
        if self.safety and self.side != "offense":
            raise ValueError("Only an offensive foul in its own end zone is a safety")


@dataclass(frozen=True)
class PresnapFoul(Foul):
    """A whistle that replaces the sampled snap."""


@dataclass(frozen=True)
class LiveFoul(Foul):
    """A foul on a snapped play, before the accept/decline decision."""


PRESNAP_FOULS = {
    foul.family: foul for foul in (
        PresnapFoul("offense_presnap_5", "offense", 5, "previous_spot"),
        PresnapFoul("defense_presnap_5", "defense", 5, "previous_spot"),
        PresnapFoul("offense_presnap_other", "offense", 5, "previous_spot"),
        PresnapFoul("defense_presnap_other", "defense", 5, "previous_spot"),
    )
}
LIVE_FOULS = {
    foul.family: foul for foul in (
        LiveFoul("offense_holding_10", "offense", 10, "previous_spot"),
        LiveFoul("offense_pass_interference_10", "offense", 10, "previous_spot"),
        LiveFoul("offense_live_5", "offense", 5, "previous_spot"),
        LiveFoul("intentional_grounding", "offense", 10, "spot", loss_of_down=True),
        LiveFoul("defense_pass_interference", "defense", 1, "spot", auto_first=True),
        LiveFoul("defense_holding_5", "defense", 5, "previous_spot", auto_first=True),
        LiveFoul("defense_personal_15", "defense", 15, "end_of_play", auto_first=True),
        LiveFoul("defense_live_5_no_first", "defense", 5, "previous_spot"),
        LiveFoul("offense_personal_15", "offense", 15, "previous_spot"),
        LiveFoul("offense_personal_15_dead_ball", "offense", 15, "end_of_play"),
        LiveFoul("offense_live_other", "offense", 5, "previous_spot"),
        LiveFoul("defense_live_other", "defense", 5, "previous_spot"),
    )
}


def enforce_foul(
    state: GameState,
    foul: PresnapFoul | LiveFoul,
    *,
    play_state_after: GameState | None = None,
    play_elapsed_seconds: float = 0,
) -> GameState:
    """Compute the enforcement spot, then use core rules for down, possession and clock.

    Core accepts a net gain and adjudicated down treatment. This layer supplies
    both from the foul and endpoint. A replayed down keeps the original line
    to gain (NFL Rule 14), so 2nd & 7 after offensive holding is 2nd & 17.
    After an offensive dead-ball foul that follows a gained first down, the
    new series is first and 10 from the enforced spot (NFL Rule 14-1-2-Item 4).
    """
    if foul.safety:
        # An offensive foul behind its own goal line is a safety when enforced
        # at the spot (NFL Rules 11-5-1-a and 8-2-1-c for grounding).
        outcome = TransitionOutcome("safety", state.yardline_100 - 100)
        return apply_outcome(state, "run", outcome, elapsed_seconds=play_elapsed_seconds)

    spot = state.yardline_100
    retained = play_state_after is not None and play_state_after.offense == state.offense
    play_stands = foul.basis == "end_of_play"
    if play_stands and foul.side == "defense":
        # A defensive personal foul is added to a gain the offense keeps. After a
        # loss, an incompletion or a change of possession it is enforced from the
        # previous spot (roughing the passer on a sack or 4th-down incompletion).
        # A safety's free-kick setup is not a dead-ball spot either.
        play_stands = (retained and play_state_after.phase == "scrimmage"
                       and play_state_after.yardline_100 < state.yardline_100)
    elif play_stands and not retained:
        raise ValueError("End-of-play enforcement requires a retained-possession endpoint")
    if play_stands:
        spot = play_state_after.yardline_100

    if foul.family == "defense_pass_interference":
        # DPI uses its own spot rule. In the end zone, use the 1, or half
        # the distance when the previous spot is inside the 2.
        position = spot - foul.yards
        if position <= 0:
            position = min(1.0, spot / 2)
    elif foul.side == "offense":
        position = spot + min(foul.yards, (100 - spot) / 2)
    else:
        position = spot - min(foul.yards, spot / 2)

    gain = state.yardline_100 - position
    earned_series = play_stands and play_state_after is not None and play_state_after.down == 1
    first = foul.auto_first or earned_series or (not foul.loss_of_down and gain >= state.yards_to_go)
    replay = not (first or foul.loss_of_down or play_stands)
    outcome = TransitionOutcome(
        "penalty", gain,
        penalty=PenaltyEnforcement(replay_down=replay, automatic_first_down=first,
                                   loss_of_down=foul.loss_of_down),
    )
    result = apply_outcome(
        state, "run", outcome,
        elapsed_seconds=0 if isinstance(foul, PresnapFoul) else play_elapsed_seconds,
    )
    return result
