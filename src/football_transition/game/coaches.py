"""AI coaches for the end-of-half game (the analogues of Melville et al.'s AI managers).

- ``EmpiricalCoach``: observed NFL behaviour. ``EmpiricalPolicy`` supplies the
  calls and 4th-down choices, and ``EmpiricalClockPolicy`` the tempo and
  timeouts. It kneels out the clock when the kneels can outlast the
  defense's timeouts, always kicks the extra point and never kicks onside.
- ``SolverCoach("lindsey")``: one-snap lookahead with the leaf as the frontier.
- ``SolverCoach("possession")``: exact backward induction over the current
  possession (the pseudo-full-game analogue).

Solver coaches play mixed equilibrium strategies; they do not model or exploit
the opponent. A ``Planner`` holds the planning laws and caches solved tables
by (quarter, offense margin, offense receives the second-half kickoff), in
memory and optionally on disk.
"""

from __future__ import annotations

import hashlib
import pickle
from collections import OrderedDict
from importlib.resources import files
from pathlib import Path
from typing import ClassVar

import numpy as np

from football_transition.core.dataset import DEFENSE
from football_transition.core.rules import GameState
from football_transition.kernel.sampler import KernelParameters
from football_transition.transition.clock import TEMPOS, EmpiricalClockPolicy
from football_transition.transition.empirical_policy import EmpiricalPolicy
from football_transition.transition.step import KNEEL_SECONDS, Models

from .laws import PlanningLaws
from .play import HalfContext, Side
from .possession import ACTIONS, KNEEL_SAFE_YARDLINE, PossessionGame, Tables
from .value import Leaf

KINDS = ("lindsey", "possession")
KNEEL_RUNOFF = 40.0  # game-clock seconds the runoff after a kneel drains, roughly


def kneel_out(state: GameState, at_dead_ball: bool = False) -> bool:
    """The leading offense can run out the clock with kneels despite the defense's timeouts.

    At a snap on ``down`` there are ``5 - down`` kneels with a runoff between each pair; at the
    dead ball after a kneel, the runoff about to happen counts too. Each kneel takes
    ``KNEEL_SECONDS`` and each runoff the defense cannot stop drains ``KNEEL_RUNOFF``. No team
    kneels where the kneels could reach its own end zone. In Q2, a team that is not trailing
    also kneels in its own territory with 30 s or less.
    """
    if state.quarter not in (2, 4):
        return False
    margin = state.offense_score - state.defense_score
    if state.yardline_100 > KNEEL_SAFE_YARDLINE:
        return False
    runoffs = 4 - state.down + int(at_dead_ball)
    drainable = (5 - state.down) * KNEEL_SECONDS + KNEEL_RUNOFF * max(0, runoffs - state.defense_timeouts)
    if margin > 0 and state.seconds_remaining <= drainable:
        return True
    return state.quarter == 2 and margin >= 0 and state.seconds_remaining <= 30 and state.yardline_100 >= 60


class EmpiricalCoach:
    name = "empirical"

    def __init__(self, policy: EmpiricalPolicy, clock: EmpiricalClockPolicy):
        self.policy, self.clock_policy = policy, clock

    def snap(self, context: HalfContext, state: GameState, side: Side, rng: np.random.Generator) -> str:
        if side == "offense" and kneel_out(state):
            return "kneel"
        offense, defense = self.policy(state, rng)
        return offense if side == "offense" else defense

    def clock(self, context, state, side, rng) -> tuple[str, bool]:
        if side == "offense" and kneel_out(state, at_dead_ball=True):
            return "drain", False
        mix, calls = self.clock_policy.probabilities(state)
        tempo = TEMPOS[int(rng.choice(len(TEMPOS), p=mix / mix.sum()))]
        return tempo, bool(rng.random() < calls[side])

    def try_choice(self, context, state, rng) -> str:
        return "extra_point"

    def kickoff_choice(self, context, state, rng) -> str:
        return "kickoff"


def fingerprint(params: KernelParameters, models: Models, leaf_path: Path | None, horizon: int,
                defense_calls: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for array in (params.mech, params.gain, params.sack, params.oob, params.time_mu, params.time_sigma,
                  params.turnover, params.turnover_td):
        h.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
    if leaf_path is not None:
        h.update(Path(leaf_path).read_bytes())
    for name in ("laws.py", "possession.py", "value.py", "matrix.py"):
        h.update(files(__package__).joinpath(name).read_bytes())
    h.update(repr((str(models.game_date), models.kickoff_rules, models.try_probabilities, horizon,
                   defense_calls)).encode())
    return h.hexdigest()[:16]


class Planner:
    """Planning laws, possession games and solved tables, cached by key."""

    MARGIN_CAP: ClassVar[dict[int, int]] = {2: 14, 4: 16}  # larger margins are planned at the cap

    def __init__(self, params: KernelParameters, models: Models, leaf: Leaf, *, horizon: int = 120,
                 defense_calls: tuple[str, ...] = DEFENSE, cache_dir: Path | None = None,
                 leaf_path: Path | None = None, keep: int = 4, margin_cap: dict[int, int] | None = None):
        self.params, self.models, self.leaf = params, models, leaf
        self.horizon, self.calls, self.keep = horizon, tuple(defense_calls), keep
        self.margin_cap = margin_cap or self.MARGIN_CAP
        self.cache_dir = None
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir) / fingerprint(params, models, leaf_path, horizon, self.calls)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._laws: dict[int, PlanningLaws] = {}
        self._games: OrderedDict[tuple, PossessionGame] = OrderedDict()
        self._tables: OrderedDict[tuple, Tables] = OrderedDict()

    def laws(self, quarter: int) -> PlanningLaws:
        if quarter not in self._laws:
            path = self.cache_dir / f"laws_q{quarter}.pkl" if self.cache_dir else None
            if path is not None and path.exists():
                self._laws[quarter] = pickle.loads(path.read_bytes())
            else:
                self._laws[quarter] = PlanningLaws.build(self.params, self.models, quarter, self.horizon)
                if path is not None:
                    _atomic_write(path, pickle.dumps(self._laws[quarter]))
        return self._laws[quarter]

    def key(self, quarter: int, margin: int, receives: bool) -> tuple[int, int, bool]:
        cap = self.margin_cap[quarter]
        return quarter, int(np.clip(margin, -cap, cap)), bool(receives) if quarter == 2 else False

    def game(self, quarter: int, margin: int, receives: bool) -> PossessionGame:
        key = self.key(quarter, margin, receives)
        if key in self._games:
            self._games.move_to_end(key)
        else:
            self._games[key] = PossessionGame(self.laws(quarter), self.leaf, key[1], key[2],
                                              defense_calls=self.calls)
            while len(self._games) > 2 * self.keep + 2:  # each game holds tens of MB of continuation arrays
                self._games.popitem(last=False)
        return self._games[key]

    def tables(self, kind: str, quarter: int, margin: int, receives: bool) -> tuple[PossessionGame, Tables]:
        key = (kind, *self.key(quarter, margin, receives))
        game = self.game(quarter, margin, receives)
        if key in self._tables:
            self._tables.move_to_end(key)
            return game, self._tables[key]
        path = self.cache_dir / f"{kind}_q{key[1]}_m{key[2]}_r{int(key[3])}.npy" if self.cache_dir else None
        if path is not None and path.exists():
            tables = game.from_snap(np.load(path), solved=kind == "possession")
        else:
            tables = game.solve() if kind == "possession" else game.lindsey()
            if path is not None:
                # Half precision on disk: the dead-ball values are rebuilt from the snap values.
                _atomic_save(path, tables.snap.astype(np.float16))
        self._tables[key] = tables
        while len(self._tables) > self.keep:
            self._tables.popitem(last=False)
        return game, tables

    def end_value(self, quarter: int, margin: int, receives: bool) -> float:
        return self.game(quarter, 0, receives).cont.end(int(margin))


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + f".{np.random.default_rng().integers(1 << 30)}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _atomic_save(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.stem + f".{np.random.default_rng().integers(1 << 30)}.tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


class SolverCoach:
    def __init__(self, planner: Planner, kind: str):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.planner, self.kind, self.name = planner, kind, kind
        self._last: tuple = (None, None)  # both teams query the same snap; solve it once

    def _receives(self, context: HalfContext, team: str) -> bool:
        return context.quarter == 2 and context.second_half_receiver == team

    def _lookup(self, context: HalfContext, state: GameState):
        margin = state.offense_score - state.defense_score
        return self.planner.tables(self.kind, context.quarter, margin, self._receives(context, state.offense))

    def _t(self, state: GameState) -> float:
        return min(state.seconds_remaining, self.planner.horizon)

    def snap(self, context: HalfContext, state: GameState, side: Side, rng: np.random.Generator) -> str:
        game, tables = self._lookup(context, state)
        key = (id(tables), state)
        if self._last[0] != key:
            self._last = (key, game.snap_decision(tables, self._t(state), state.yardline_100, state.down,
                                                  state.yards_to_go, state.offense_timeouts, state.defense_timeouts))
        decision = self._last[1]
        if side == "offense":
            return ACTIONS[int(rng.choice(len(ACTIONS), p=decision.offense))]
        return game.calls[int(rng.choice(len(game.calls), p=decision.defense))]

    def clock(self, context, state, side, rng) -> tuple[str, bool]:
        game, tables = self._lookup(context, state)
        options = game.clock_options(tables, self._t(state), state.yardline_100, state.down, state.yards_to_go,
                                     state.offense_timeouts, state.defense_timeouts)
        if side == "offense":
            return options.best_tempo, options.offense_calls_timeout
        return "normal", options.defense_calls_timeout

    def _index(self, state: GameState) -> tuple[int, int, int]:
        t = round(min(state.seconds_remaining, self.planner.horizon))
        return t, state.offense_timeouts, state.defense_timeouts

    def try_choice(self, context, state, rng) -> str:
        game = self.planner.game(context.quarter, 0, self._receives(context, state.offense))
        values = game.cont.try_values(state.offense_score - 6 - state.defense_score)
        t, a, b = self._index(state)
        return max(values, key=lambda name: values[name][t, a, b])

    def kickoff_choice(self, context, state, rng) -> str:
        game = self.planner.game(context.quarter, 0, self._receives(context, state.offense))
        t, a, b = self._index(state)
        onside = game.cont.kick_choice(state.offense_score - state.defense_score)[t, a, b]
        return "onside_kick" if onside else "kickoff"
