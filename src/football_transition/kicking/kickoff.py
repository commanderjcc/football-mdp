"""Conditional discrete kickoff endpoints, with frozen pregame kicker history."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from importlib.resources import files
from pathlib import Path
from typing import Literal

import numpy as np

from football_transition.mdp_optimized.weather.nflverse_game_weather import GameWeather

from .model import UNKNOWN_WEATHER, weather_terms

KickType = Literal["standard", "onside"]
RuleSet = Literal["traditional", "dynamic_2024"]
BANDWIDTH = np.array([10., 1., 2., 2., 1., .2])


@dataclass(frozen=True)
class KickoffEndpoint:
    """Field coordinate is yards to the possessing team's opponent goal line.

    Scoring endpoints have no possession/coordinate: external rules handle the
    try or next kickoff. Points are signed from the kicking team's perspective.
    """
    event: str
    possession: str | None
    yardline_100: int | None
    kicking_points: int = 0


def support(rules: RuleSet) -> tuple[KickoffEndpoint, ...]:
    if rules not in ("traditional", "dynamic_2024"):
        raise ValueError("Supported rules are traditional (2021–2023) and dynamic_2024")
    touchbacks = [75, 80] if rules == "traditional" else [70, 80]
    return tuple(
        [KickoffEndpoint("touchback", "receiving", y) for y in touchbacks]
        + [KickoffEndpoint("possession", side, y) for side in ("receiving", "kicking") for y in range(1, 100)]
        + [KickoffEndpoint("touchdown", None, None, p) for p in (-6, 6)]
        + [KickoffEndpoint("safety", None, None, p) for p in (-2, 2)]
    )


def history_key(kind: str, rules: str, kicker: str) -> str:
    return f"{kind}|{rules}|{kicker}"


def historical_rate(kind: str, counts: tuple[int, int] | list[int]) -> float:
    total, successes = counts
    return (successes + 20 * (.65 if kind == "standard" else .1)) / (total + 20)


@dataclass
class KickoffModel:
    history_through: date
    groups: dict
    histories: dict[str, list[int]]

    @classmethod
    def load(cls, path: Path | None = None) -> KickoffModel:
        source = files(__package__).joinpath("kickoff_model.json") if path is None else path
        artifact = json.loads(source.read_text(encoding="utf-8"))
        if artifact["schema_version"] != 1:
            raise ValueError("Unsupported kickoff artifact version")
        return cls(date.fromisoformat(artifact["history_through"]), artifact["groups"], artifact["histories"])

    def probabilities(
        self, *, kick_type: KickType, rules: RuleSet, kick_from_own_yard: float,
        game_date: date, weather: GameWeather = UNKNOWN_WEATHER,
        intended_kicker_id: str | None = None,
    ) -> dict[KickoffEndpoint, float]:
        """Return a normalized joint endpoint law for a clean, counted kickoff.

        `kick_from_own_yard=35` is the usual kick line; a safety kick is typically
        from 20. Rules must be explicitly chosen; 2025+ rule sets are unsupported.
        """
        if game_date <= self.history_through:
            raise ValueError(f"Game date must follow history through {self.history_through}")
        if kick_type not in ("standard", "onside"):
            raise ValueError("kick_type must be standard or onside")
        endpoints = support(rules)
        if not np.isfinite(kick_from_own_yard) or not 1 <= kick_from_own_yard <= 99:
            raise ValueError("Kick origin must be an own-field coordinate in [1, 99]")
        key = history_key(kick_type, rules, intended_kicker_id or "")
        rate = historical_rate(kick_type, self.histories.get(key, [0, 0]))
        query = np.array([kick_from_own_yard, *weather_terms(weather), rate])
        probs = self._predict(kick_type, rules, query, dimensions=6)
        return dict(zip(endpoints, probs.tolist(), strict=True))

    def _predict(self, kind: str, rules: str, query: np.ndarray, dimensions: int) -> np.ndarray:
        group = self.groups[f"{kind}|{rules}"]
        features = np.asarray(group["features"], dtype=float)
        labels = np.asarray(group["labels"], dtype=int)
        size = len(support(rules))
        base = (np.bincount(labels, minlength=size) + 1 / size) / (len(labels) + 1)
        if dimensions == 0:
            return base
        delta = (features[:, :dimensions] - query[:dimensions]) / BANDWIDTH[:dimensions]
        weights = np.exp(-.5 * (delta ** 2).sum(axis=1))
        local = (np.bincount(labels, weights=weights, minlength=size) + base) / (weights.sum() + 1)
        return .8 * local + .2 * base

    def sample(self, *, rng: np.random.Generator, **kwargs) -> KickoffEndpoint:
        probabilities = self.probabilities(**kwargs)
        endpoints = list(probabilities)
        return endpoints[int(rng.choice(len(endpoints), p=list(probabilities.values())))]
