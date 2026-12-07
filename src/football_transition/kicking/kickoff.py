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
RuleSet = Literal["traditional", "dynamic_2024", "dynamic_2025"]
TOUCHBACKS = {"traditional": (75, 80), "dynamic_2024": (70, 80), "dynamic_2025": (65, 80)}
PRIOR_KICKS = 20
BANDWIDTH = np.array([10., 1., 2., 2., 1., .2])
CLOCK_GRID = np.arange(901)
CLOCK_PRIOR = np.exp(-CLOCK_GRID / 5.)
CLOCK_PRIOR /= CLOCK_PRIOR.sum()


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


@dataclass(frozen=True)
class KickoffTransition:
    """Endpoint plus capped game-clock decrement; unknown timing remains None."""

    endpoint: KickoffEndpoint
    game_clock_seconds: int | None
    next_clock_seconds: int | None
    period_expired: bool | None
    clock_running: bool = False


def clock_transition(endpoint: KickoffEndpoint, duration: int | None, remaining: int) -> KickoffTransition:
    if duration is None:
        return KickoffTransition(endpoint, None, None, None)
    spent = min(duration, remaining)
    return KickoffTransition(endpoint, spent, remaining - spent, spent == remaining)


def validate_clock(remaining: int) -> None:
    if (isinstance(remaining, bool) or not isinstance(remaining, (int, np.integer))
            or not 1 <= remaining <= 900):
        raise ValueError("Period clock must be integer seconds in [1, 900]")


def rules_for_date(game_date: date) -> RuleSet:
    """Switch at each era's preseason debut, including the following winter."""
    if game_date >= date(2025, 7, 31):
        return "dynamic_2025"
    if game_date >= date(2024, 8, 1):
        return "dynamic_2024"
    return "traditional"


def support(rules: RuleSet) -> tuple[KickoffEndpoint, ...]:
    if rules not in TOUCHBACKS:
        raise ValueError("Supported rules are traditional (2021–2023), dynamic_2024 and dynamic_2025")
    # The deep end-zone touchback moved to the 35 in 2025. A kick that
    # first lands in the landing zone (goal line to the 20) still gets the 20
    # if it goes into the end zone for a touchback.
    touchbacks = TOUCHBACKS[rules]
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
        package = files(__package__)
        source = package.joinpath("kickoff_model.json") if path is None else path
        artifact = json.loads(source.read_text(encoding="utf-8"))
        if artifact["schema_version"] not in (1, 2):
            raise ValueError("Unsupported kickoff artifact version")
        if path is None:
            calibration = json.loads(package.joinpath("kickoff_2025_model.json").read_text(encoding="utf-8"))
            artifact["groups"].update(calibration["groups"])
            artifact["histories"].update(calibration["histories"])
        return cls(date.fromisoformat(artifact["history_through"]), artifact["groups"], artifact["histories"])

    def probabilities(
        self, *, kick_type: KickType, rules: RuleSet, kick_from_own_yard: float,
        game_date: date, weather: GameWeather = UNKNOWN_WEATHER,
        intended_kicker_id: str | None = None,
    ) -> dict[KickoffEndpoint, float]:
        """Return a normalized joint endpoint law for a clean, counted kickoff.

        `kick_from_own_yard=35` is the usual kick line; a safety kick is typically
        from 20. Rules must be explicitly chosen.
        """
        query = self._query(kick_type=kick_type, rules=rules, kick_from_own_yard=kick_from_own_yard,
                            game_date=game_date, weather=weather, intended_kicker_id=intended_kicker_id)
        probs = self._predict(kick_type, rules, query, dimensions=6, game_date=game_date)
        return dict(zip(support(rules), probs.tolist(), strict=True))

    def _query(
        self, *, kick_type: KickType, rules: RuleSet, kick_from_own_yard: float,
        game_date: date, weather: GameWeather = UNKNOWN_WEATHER,
        intended_kicker_id: str | None = None,
    ) -> np.ndarray:
        if game_date <= self.history_through:
            raise ValueError(f"Game date must follow history through {self.history_through}")
        if kick_type not in ("standard", "onside"):
            raise ValueError("kick_type must be standard or onside")
        support(rules)
        if not np.isfinite(kick_from_own_yard) or not 1 <= kick_from_own_yard <= 99:
            raise ValueError("Kick origin must be an own-field coordinate in [1, 99]")
        history_rules = "dynamic_2024" if self._use_prior(kick_type, rules, game_date) else rules
        key = history_key(kick_type, history_rules, intended_kicker_id or "")
        rate = historical_rate(kick_type, self.histories.get(key, [0, 0]))
        return np.array([kick_from_own_yard, *weather_terms(weather), rate])

    def _use_prior(self, kind: str, rules: str, game_date: date | None) -> bool:
        if rules != "dynamic_2025":
            return False
        group = self.groups.get(f"{kind}|{rules}")
        return group is None or (game_date is not None and game_date <= date.fromisoformat(group["fit_through"]))

    def _predict(
        self, kind: str, rules: str, query: np.ndarray, dimensions: int, *, game_date: date | None = None,
    ) -> np.ndarray:
        # Endpoint order aligns across the dynamic eras: the first bin moves
        # from the 30 to the 35 and all other bins keep their meaning.
        if self._use_prior(kind, rules, game_date):
            return self._predict(kind, "dynamic_2024", query, dimensions)
        group = self.groups[f"{kind}|{rules}"]
        labels = np.asarray(group["labels"], dtype=int)
        size = len(support(rules))
        counts = np.bincount(labels, minlength=size)
        if rules == "dynamic_2025":
            prior = self._predict(kind, "dynamic_2024", query, dimensions=0)
            base = (counts + PRIOR_KICKS * prior) / (len(labels) + PRIOR_KICKS)
        else:
            base = (counts + 1 / size) / (len(labels) + 1)
        if dimensions == 0:
            return base
        features = np.asarray(group["features"], dtype=float)
        delta = (features[:, :dimensions] - query[:dimensions]) / BANDWIDTH[:dimensions]
        weights = np.exp(-.5 * (delta ** 2).sum(axis=1))
        local = (np.bincount(labels, weights=weights, minlength=size) + base) / (weights.sum() + 1)
        return .8 * local + .2 * base

    def sample(self, *, rng: np.random.Generator, **kwargs) -> KickoffEndpoint:
        probabilities = self.probabilities(**kwargs)
        endpoints = list(probabilities)
        return endpoints[int(rng.choice(len(endpoints), p=list(probabilities.values())))]

    def _clock_pmf(
        self, endpoint: KickoffEndpoint, kind: str, rules: str, query: np.ndarray,
        *, conditional: bool = True, game_date: date | None = None,
    ) -> np.ndarray | None:
        if self._use_prior(kind, rules, game_date):
            prior_endpoint = support("dynamic_2024")[support(rules).index(endpoint)]
            return self._clock_pmf(prior_endpoint, kind, "dynamic_2024", query, conditional=conditional)
        group = self.groups[f"{kind}|{rules}"]
        # Version-1 endpoint-only artifacts remain loadable and explicitly untimed.
        if "clock_seconds" not in group:
            return None
        seconds = np.array([np.nan if x is None else x for x in group["clock_seconds"]], dtype=float)
        valid = np.isfinite(seconds)
        endpoints = support(rules)
        labels = np.asarray(group["labels"], dtype=int)
        identity = (endpoint.event, endpoint.possession, endpoint.kicking_points)
        if conditional:
            matches = np.array([(e.event, e.possession, e.kicking_points) == identity for e in endpoints])
            valid &= matches[labels]
        if not valid.any():
            if rules == "dynamic_2025":
                prior_endpoint = support("dynamic_2024")[endpoints.index(endpoint)]
                return self._clock_pmf(prior_endpoint, kind, "dynamic_2024", query, conditional=conditional)
            return None
        values = seconds[valid].astype(int)
        counts = np.bincount(values, minlength=901)
        base = (counts + .1 * CLOCK_PRIOR) / (len(values) + .1)
        if not conditional:
            return base
        features = np.asarray(group["features"], dtype=float)[valid]
        delta = (features - query) / BANDWIDTH
        distance = (delta ** 2).sum(axis=1)
        if endpoint.yardline_100 is not None:
            fields = np.array([endpoints[i].yardline_100 for i in labels[valid]], dtype=float)
            distance += ((fields - endpoint.yardline_100) / 20.) ** 2
        weights = np.exp(-.5 * distance)
        local = (np.bincount(values, weights=weights, minlength=901) + base) / (weights.sum() + 1)
        return .8 * local + .2 * base

    def clock_probabilities(self, endpoint: KickoffEndpoint, **kwargs) -> dict[int, float] | None:
        """Uncapped game-clock demand conditional on an endpoint; None if unsupported.

        Takes the same keyword context as `probabilities`. Never infer elapsed
        live or wall time from this distribution. Use the transition API to cap
        consumption at the supplied period clock.
        """
        query = self._query(**kwargs)
        if endpoint not in support(kwargs["rules"]):
            raise ValueError("Endpoint is outside the requested rules' support")
        pmf = self._clock_pmf(endpoint, kwargs["kick_type"], kwargs["rules"], query, game_date=kwargs["game_date"])
        return None if pmf is None else dict(enumerate(pmf.tolist()))

    def transition_probabilities(
        self, *, quarter_seconds_remaining: int, **kwargs,
    ) -> dict[KickoffTransition, float]:
        """Joint physical endpoint and clock state, preserving unknown timing mass.

        Expiration caps clock consumption, not the physical return. This method
        may produce many integer endpoint/time states; `sample_transition` draws
        directly without materializing the full law.
        """
        validate_clock(quarter_seconds_remaining)
        query = self._query(**kwargs)
        endpoints = self.probabilities(**kwargs)
        result = {}
        for endpoint, probability in endpoints.items():
            pmf = self._clock_pmf(endpoint, kwargs["kick_type"], kwargs["rules"], query, game_date=kwargs["game_date"])
            if pmf is None:
                result[clock_transition(endpoint, None, quarter_seconds_remaining)] = probability
                continue
            capped = np.concatenate((pmf[:quarter_seconds_remaining], [pmf[quarter_seconds_remaining:].sum()]))
            for duration, p in enumerate(capped):
                result[clock_transition(endpoint, duration, quarter_seconds_remaining)] = probability * float(p)
        return result

    def sample_transition(
        self, *, rng: np.random.Generator, quarter_seconds_remaining: int, **kwargs,
    ) -> KickoffTransition:
        """Sample a coupled physical/clock result; the clock stops after a kickoff."""
        validate_clock(quarter_seconds_remaining)
        query = self._query(**kwargs)
        endpoint = self.sample(rng=rng, **kwargs)
        pmf = self._clock_pmf(endpoint, kwargs["kick_type"], kwargs["rules"], query, game_date=kwargs["game_date"])
        duration = None if pmf is None else int(rng.choice(CLOCK_GRID, p=pmf))
        return clock_transition(endpoint, duration, quarter_seconds_remaining)
