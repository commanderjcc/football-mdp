"""Versioned categorical hazards for the two stages of a scrimmage opportunity."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from importlib.resources import files
from pathlib import Path
from typing import Literal, overload

import numpy as np

from football_transition.core.rules import GameState

from .rules import LIVE_FOULS, PRESNAP_FOULS, LiveFoul, PresnapFoul

Stage = Literal["presnap", "live"]
CALLS = ("run", "short_pass", "long_pass", "unknown")
LABELS = {"presnap": ("none", *PRESNAP_FOULS), "live": ("none", *LIVE_FOULS)}
LEVELS = {"presnap": (4, 4, 4, 2), "live": (4, 4, 4, 2, len(CALLS))}
# Offensive fouls that can occur in the offense's own end zone, binned by
# yards to that goal line. Past the last cut a safety is treated as impossible.
SAFETY_FAMILIES = ("offense_holding_10", "intentional_grounding")
SAFETY_CUTS = (4, 8, 12, 20)


def context(down: int, distance: float, yardline: float, home: bool) -> tuple[int, int, int, int]:
    return (
        int(down) - 1,
        sum(distance > cut for cut in (2, 6, 10)),
        sum(yardline > cut for cut in (10, 20, 80)),
        int(home),
    )


def safety_bin(yardline: float) -> int | None:
    """Bin yards to the offense's own goal line, or None beyond the last cut."""
    distance = 100 - yardline
    if distance > SAFETY_CUTS[-1]:
        return None
    return sum(distance > cut for cut in SAFETY_CUTS[:-1])


@dataclass(frozen=True)
class PenaltyModel:
    """Two categorical laws, DPI spot yards and own-end-zone safety rates."""

    tables: dict[str, np.ndarray]
    home_share: float
    dpi_yards: dict[int, float]
    end_zone_safety: dict[str, tuple[float, ...]]

    @classmethod
    def load(cls, path: Path | None = None) -> PenaltyModel:
        source = files(__package__).joinpath("penalty_model.json") if path is None else path
        artifact = json.loads(source.read_text(encoding="utf-8"))
        if artifact["schema_version"] != 2:
            raise ValueError("Unsupported penalty model version")
        tables = {}
        for stage, levels in LEVELS.items():
            if tuple(artifact["labels"][stage]) != LABELS[stage]:
                raise ValueError(f"Unexpected {stage} foul catalogue in penalty artifact")
            tables[stage] = np.asarray(artifact["tables"][stage]).reshape(*levels, len(LABELS[stage]))
        if tuple(artifact["end_zone_safety"]["cuts"]) != SAFETY_CUTS:
            raise ValueError("Unexpected end-zone safety bins in penalty artifact")
        safety = {family: tuple(artifact["end_zone_safety"]["rates"][family]) for family in SAFETY_FAMILIES}
        dpi_yards = {int(k): v for k, v in artifact["dpi_yards"].items()}
        return cls(tables, artifact["home_share"], dpi_yards, safety)

    def _lookup(
        self, stage: Stage, state: GameState, home: bool | None, call: str | None = None,
    ) -> np.ndarray:
        if state.phase != "scrimmage":
            raise ValueError("Penalty probabilities require a scrimmage state")
        tail = () if call is None else (CALLS.index(call),)
        index = context(state.down, state.yards_to_go, state.yardline_100, bool(home))
        table = self.tables[stage]
        if home is None:
            return ((1 - self.home_share) * table[(*index, *tail)] +
                    self.home_share * table[(*index[:3], 1, *tail)])
        return table[(*index, *tail)]

    def presnap_proba(
        self, state: GameState, *, offense_is_home: bool | None = None,
    ) -> dict[PresnapFoul | None, float]:
        probabilities = self._lookup("presnap", state, offense_is_home)
        return dict(zip((None, *PRESNAP_FOULS.values()), map(float, probabilities), strict=True))

    def live_proba(
        self, state: GameState, offensive_call: str, *,
        defensive_call: str | None = None, offense_is_home: bool | None = None,
    ) -> dict[LiveFoul | None, float]:
        """Condition on a snap occurring. PBP cannot identify the defensive call."""
        call = "short_pass" if offensive_call == "screen" else offensive_call
        if call not in CALLS[:-1]:
            raise ValueError(f"Unknown scrimmage call: {offensive_call}")
        probabilities = self._lookup("live", state, offense_is_home, call)
        law: dict[LiveFoul | None, float] = {None: float(probabilities[0])}
        safety_index = safety_bin(state.yardline_100)
        for foul, probability in zip(LIVE_FOULS.values(), probabilities[1:], strict=True):
            if foul.family == "defense_pass_interference":
                for yards, weight in self.dpi_yards.items():
                    law[replace(foul, yards=yards)] = float(probability * weight)
            elif foul.family in self.end_zone_safety and safety_index is not None:
                rate = self.end_zone_safety[foul.family][safety_index]
                law[foul] = float(probability * (1 - rate))
                law[replace(foul, safety=True)] = float(probability * rate)
            else:
                law[foul] = float(probability)
        return law

    @overload
    def predict_proba(
        self, state: GameState, offensive_call: None = None, *,
        defensive_call: str | None = None, offense_is_home: bool | None = None,
    ) -> dict[PresnapFoul | None, float]: ...

    @overload
    def predict_proba(
        self, state: GameState, offensive_call: str, *,
        defensive_call: str | None = None, offense_is_home: bool | None = None,
    ) -> dict[LiveFoul | None, float]: ...

    def predict_proba(
        self, state: GameState, offensive_call: str | None = None, *,
        defensive_call: str | None = None, offense_is_home: bool | None = None,
    ) -> dict[PresnapFoul | None, float] | dict[LiveFoul | None, float]:
        """Return the pre-snap law by default, or the live law for a supplied call."""
        if offensive_call is None:
            return self.presnap_proba(state, offense_is_home=offense_is_home)
        return self.live_proba(
            state, offensive_call, defensive_call=defensive_call, offense_is_home=offense_is_home,
        )

    @overload
    def sample(
        self, state: GameState, offensive_call: None = None, *, rng: np.random.Generator,
        defensive_call: str | None = None, offense_is_home: bool | None = None,
    ) -> PresnapFoul | None: ...

    @overload
    def sample(
        self, state: GameState, offensive_call: str, *, rng: np.random.Generator,
        defensive_call: str | None = None, offense_is_home: bool | None = None,
    ) -> LiveFoul | None: ...

    def sample(
        self, state: GameState, offensive_call: str | None = None, *, rng: np.random.Generator,
        defensive_call: str | None = None, offense_is_home: bool | None = None,
    ) -> PresnapFoul | LiveFoul | None:
        if offensive_call is None:
            law = self.predict_proba(state, offense_is_home=offense_is_home)
        else:
            law = self.predict_proba(
                state, offensive_call, defensive_call=defensive_call, offense_is_home=offense_is_home,
            )
        return tuple(law)[rng.choice(len(law), p=list(law.values()))]
