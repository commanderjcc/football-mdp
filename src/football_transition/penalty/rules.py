"""Single-foul administration for the scrimmage penalty model."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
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

    def __post_init__(self) -> None:
        if not math.isfinite(self.yards) or self.yards <= 0:
            raise ValueError("Foul yards must be positive and finite")
        if self.auto_first and self.loss_of_down:
            raise ValueError("Conflicting foul down administration")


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
    both from the foul and endpoint. Replays follow the model's moving
    line-to-gain convention, with the goal line as the furthest target.
    """
    spot = state.yardline_100
    play_stands = foul.basis == "end_of_play"
    if play_stands:
        if play_state_after is None or play_state_after.offense != state.offense:
            raise ValueError("End-of-play enforcement requires a retained-possession endpoint")
        spot = play_state_after.yardline_100

    if foul.family == "defense_pass_interference":
        # DPI uses its own spot rule. In the end zone, use the 1, or half
        # the distance when the previous spot is inside the 2.
        position = spot - foul.yards
        if position <= 0:
            position = min(1.0, spot / 2)
    elif foul.side == "offense":
        # TODO: End-zone grounding and other spot fouls that create a safety.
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
    if replay:
        distance = position if state.yards_to_go >= state.yardline_100 else min(state.yards_to_go, position)
        result = replace(result, yards_to_go=distance)
    return result
