"""Compose a sampled clean scrimmage endpoint and a sampled foul."""

from __future__ import annotations

import math
from collections.abc import Callable

from football_transition.core.rules import GameState

from .rules import LiveFoul, PresnapFoul, enforce_foul


def resolve_snap(
    state: GameState,
    offensive_call: str,
    play_state_after: GameState | None,
    play_elapsed_seconds: float,
    foul: PresnapFoul | LiveFoul | None,
    *,
    accept: Callable[[GameState, GameState], bool] | None = None,
) -> GameState:
    """Resolve one opportunity; the value hook receives (enforced, clean).

    A pre-snap whistle needs no clean endpoint. On an eligible live foul, the
    default favors the non-offending side by score, possession, new series
    and field position, in that order. A tie keeps the clean endpoint.
    """
    if state.phase != "scrimmage":
        raise ValueError("The penalty model only resolves scrimmage calls")
    if offensive_call not in {"run", "screen", "short_pass", "long_pass"}:
        raise ValueError(f"Unknown scrimmage call: {offensive_call}")
    if isinstance(foul, PresnapFoul):
        return enforce_foul(state, foul)
    if play_state_after is None:
        raise ValueError("A snapped play requires a clean endpoint")
    if foul is None:
        return play_state_after

    clean = play_state_after
    scored = clean.scores != state.scores
    changed = clean.offense != state.offense
    # An offense score stands against a defensive foul, and any score stands
    # against an offensive dead-ball foul (try/kickoff enforcement is out of
    # scope). A defensive foul on a turnover, such as DPI on an interception or
    # roughing on a 4th-down incompletion, is weighed like any other.
    offense_scored = clean.scores[state.offense] > state.offense_score
    if (offense_scored and foul.side == "defense") or (
        foul.side == "offense" and foul.basis == "end_of_play" and (scored or changed)
    ):
        return clean

    enforced = enforce_foul(
        state, foul, play_state_after=clean, play_elapsed_seconds=play_elapsed_seconds,
    )
    if accept is not None:
        return enforced if accept(enforced, clean) else clean

    def value(endpoint: GameState, new_series: bool) -> tuple[int, bool, bool, float, float]:
        retains_ball = endpoint.offense == state.offense
        scores = endpoint.scores
        gain = state.yardline_100 - (
            endpoint.yardline_100 if retains_ball else 100 - endpoint.yardline_100
        )
        # Within a series, compare yards needed per down left before 4th, so
        # 3rd & 20 beats 4th & 10 but 2nd & 8 beats 1st & 20.
        need = 0.0
        if retains_ball and not new_series:
            need = math.inf if endpoint.down == 4 else endpoint.yards_to_go / (4 - endpoint.down)
        return (scores[state.offense] - scores[state.defense], retains_ball,
                retains_ball and new_series, -need, gain)

    enforced_gain = state.yardline_100 - enforced.yardline_100
    new_series = foul.auto_first or (
        not foul.loss_of_down and (
            enforced_gain >= state.yards_to_go or (foul.basis == "end_of_play" and clean.down == 1)
        )
    )
    penalty_value = value(enforced, new_series)
    clean_value = value(clean, clean.down == 1)
    accepted = penalty_value > clean_value if foul.side == "defense" else penalty_value < clean_value
    return enforced if accepted else clean
