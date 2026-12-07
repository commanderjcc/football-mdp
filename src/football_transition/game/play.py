"""Play the end of a half between two coaches in the full simulator.

Each team's coach makes that team's decisions. As the offense it picks the
call, kneel, spike, field goal or punt, the tempo and any offensive timeout,
the try, and the kickoff. As the defense it picks the call and any defensive
timeout. The two snap decisions are made without seeing each other. At a
running-clock dead ball, the offense decides on its timeout first.

Chance is the shipped composed transition: ``step`` (kernel, penalties,
special teams, tries) and ``BetweenPlayClock.advance``. Utility is team A's
win probability at the end of the half. In Q4 that is 1, ½ (tie) or 0. In Q2
it is the win-probability leaf at the second-half kickoff, from
``Continuation.end``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from football_transition.core.rules import GameState, UnsupportedTransitionError
from football_transition.transition.clock import ClockDecision
from football_transition.transition.step import Models, step

Side = Literal["offense", "defense"]


@dataclass(frozen=True)
class HalfContext:
    quarter: int
    second_half_receiver: str | None = None  # Q2 only: the team receiving the second-half kickoff


class Coach(Protocol):
    name: str

    def snap(self, context: HalfContext, state: GameState, side: Side, rng: np.random.Generator) -> str:
        """Offense: run/screen/short/deep/kneel/spike/field_goal/punt. Defense: a defensive call."""
        ...

    def clock(self, context: HalfContext, state: GameState, side: Side,
              rng: np.random.Generator) -> tuple[str, bool]:
        """(tempo, call a timeout); the defense's tempo is ignored."""
        ...

    def try_choice(self, context: HalfContext, state: GameState, rng: np.random.Generator) -> str: ...

    def kickoff_choice(self, context: HalfContext, state: GameState, rng: np.random.Generator) -> str: ...


@dataclass
class HalfResult:
    utility: float  # team A's win probability at the end of the half (nan if unsupported)
    margin: int  # team A's final margin
    plays: int
    status: str  # complete | unsupported | play_limit
    actions: Counter = field(default_factory=Counter)  # (team, decision) counts


def play_half(start: GameState, team_a: str, coaches: dict[str, Coach], context: HalfContext, *, kernel,
              models: Models, rng: np.random.Generator, end_value: Callable[[int], float],
              max_plays: int = 150) -> HalfResult:
    """Play from a snap state in Q2 or Q4 to the end of the half.

    ``end_value(margin)`` maps team A's final margin to its utility.
    """
    if start.quarter != context.quarter or start.quarter not in (2, 4):
        raise ValueError("Start in the context's quarter, Q2 or Q4")
    state, plays, actions = start, 0, Counter()
    try:
        while state.phase not in {"period_end", "final"}:
            if plays >= max_plays:
                return HalfResult(np.nan, _margin(state, team_a), plays, "play_limit", actions)
            off, de = state.offense, state.defense
            if state.phase == "scrimmage":
                action = coaches[off].snap(context, state, "offense", rng)
                call = coaches[de].snap(context, state, "defense", rng)
                actions[(off, action)] += 1
                state = step(state, action, call, rng, kernel=kernel, models=models).state
                plays += 1
                if state.phase == "scrimmage":
                    state = _clock(state, coaches, context, models, rng, actions)
            elif state.phase == "try":
                action = coaches[off].try_choice(context, state, rng)
                actions[(off, action)] += 1
                state = step(state, action, "balanced_zone", rng, kernel=kernel, models=models).state
            else:  # kickoff or free kick
                action = coaches[off].kickoff_choice(context, state, rng) if state.phase == "kickoff" else "kickoff"
                actions[(off, action)] += 1
                state = step(state, action, "balanced_zone", rng, kernel=kernel, models=models).state
    except UnsupportedTransitionError:
        return HalfResult(np.nan, _margin(state, team_a), plays, "unsupported", actions)
    margin = _margin(state, team_a)
    return HalfResult(end_value(margin), margin, plays, "complete", actions)


def _margin(state: GameState, team: str) -> int:
    scores = state.scores
    other = state.defense if team == state.offense else state.offense
    return scores[team] - scores[other]


def _clock(state: GameState, coaches: dict[str, Coach], context: HalfContext, models: Models,
           rng: np.random.Generator, actions: Counter) -> GameState:
    off, de = state.offense, state.defense
    if state.clock_restart == "snap":
        return models.clock.advance(state, ClockDecision(), rng).state
    tempo, offense_timeout = coaches[off].clock(context, state, "offense", rng)
    timeout = "offense" if offense_timeout and state.offense_timeouts > 0 else None
    if timeout is None and state.defense_timeouts > 0 and coaches[de].clock(context, state, "defense", rng)[1]:
        timeout = "defense"
    if timeout:
        actions[(off if timeout == "offense" else de, "timeout")] += 1
    else:
        actions[(off, tempo)] += 1
    return models.clock.advance(state, ClockDecision(tempo, timeout), rng).state
