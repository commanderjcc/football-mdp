"""A historical donor law for joint, penalty-free NFL punt transitions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from importlib.resources import files
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from football_transition.mdp_optimized.weather.nflverse_game_weather import GameWeather

from .model import UNKNOWN_WEATHER, clock_terms, weather_terms


def _clamp_clock(law: dict[int | None, float], remaining: int | None) -> dict[int | None, float]:
    result: dict[int | None, float] = {}
    for seconds, probability in law.items():
        value = min(seconds, remaining) if seconds is not None and remaining is not None else seconds
        result[value] = result.get(value, 0.0) + probability
    return result


@dataclass(frozen=True)
class PuntTransition:
    """Spot is yards to the goal of the team possessing the ball after the punt.

    Points are signed from the punting team's perspective, before a try.
    Scoring transitions have no scrimmage spot; possession names the scoring team.
    """

    outcome: str
    possession: str  # "kicking" or "receiving", relative to the input offense
    yardline_100: int | None
    points: int = 0
    game_clock_seconds: int | None = None
    clock_running: bool | None = None
    quarter_seconds_remaining: int | None = None
    period_ended: bool | None = None

    @property
    def requires_timing_resolution(self) -> bool:
        return self.game_clock_seconds is None or self.clock_running is None


@dataclass
class PuntModel:
    """Smoothed empirical joint law, with a frozen, shrunk punter-specific history."""

    history_through: date
    donors: list[dict]
    use_weather: bool = True
    use_history: bool = True
    use_clock_context: bool = True

    @classmethod
    def load(cls, path: Path | None = None) -> PuntModel:
        source = files(__package__).joinpath("punt_model.json") if path is None else path
        artifact = json.loads(source.read_text(encoding="utf-8"))
        if artifact["schema_version"] != 2:
            raise ValueError("Unsupported punt model version")
        return cls(date.fromisoformat(artifact["history_through"]), artifact["donors"])

    @cached_property
    def _arrays(self) -> tuple:
        starts = np.asarray([d["start"] for d in self.donors])
        weather = np.asarray([d["weather"] for d in self.donors])
        punters = np.asarray([d["punter"] for d in self.donors], dtype=object)
        net = np.asarray([d["net"] for d in self.donors])
        keys = [(d["outcome"], d["possession"], d["points"], d["clock_stopped"], d["blocked"]) for d in self.donors]
        groups = {key: np.asarray([k == key for k in keys]) for key in dict.fromkeys(keys)}
        clock = np.asarray([d["game_clock_seconds"] if d["game_clock_seconds"] is not None
                            else np.nan for d in self.donors])
        context = np.asarray([d["clock_context"] if d["clock_context"] is not None
                              else [np.nan] * 4 for d in self.donors])
        return starts, weather, punters, net, groups, clock, context

    def _weights(
        self, yardline_100: float, game_date: date, weather: GameWeather, intended_punter_id: str | None,
        quarter: int | None = None, quarter_seconds_remaining: int | None = None,
    ) -> np.ndarray:
        if not np.isfinite(yardline_100) or not 0 < yardline_100 < 100:
            raise ValueError("yardline_100 must be finite and strictly between 0 and 100")
        if game_date <= self.history_through:
            raise ValueError(f"Game date must follow the model's history through {self.history_through}")
        encoded = np.asarray(weather_terms(weather))
        starts, historical_weather, punters, _, _, _, historical_context = self._arrays
        log_weights = -0.5 * ((starts - yardline_100) / 12) ** 2
        if self.use_weather:
            # Broad similarity terms: 10mph wind, 20F temperature and exposure/precipitation.
            log_weights -= 0.5 * np.sum((historical_weather - encoded) ** 2, axis=1)
        if quarter is not None:
            if isinstance(quarter, bool) or not isinstance(quarter, (int, np.integer)) or quarter < 1:
                raise ValueError("quarter must be a positive integer")
            context = np.asarray(clock_terms(quarter, quarter_seconds_remaining))
            if self.use_clock_context:
                known = np.isfinite(historical_context).all(axis=1)
                log_weights[known] -= 0.5 * np.sum((historical_context[known] - context) ** 2, axis=1)
        weights = np.exp(log_weights - log_weights.max())
        weights /= weights.sum()
        if self.use_history and intended_punter_id is not None:
            match = punters == intended_punter_id
            count = int(match.sum())
            if count:
                personal = np.zeros_like(weights)
                personal[match] = np.exp(log_weights[match] - log_weights[match].max())
                personal /= personal.sum()
                share = count / (count + 80)
                weights = (1 - share) * weights + share * personal

        return weights

    def _timing_law(self, key: tuple, weights: np.ndarray) -> dict[int | None, float]:
        # Timing is conditional on the generated outcome/possession/score cell.
        # Missing/censored labels are not modeled as random clock outcomes.
        _, _, _, _, groups, clock, _ = self._arrays
        if key[-1]:  # A blocked muff must never borrow unblocked-muff timing.
            return {None: 1.0}
        mask = groups[key] & np.isfinite(clock)
        if mask.sum() < 10:
            return {None: 1.0}
        local = weights[mask]
        local = local / local.sum() if local.sum() else np.full(mask.sum(), 1 / mask.sum())
        mass = np.bincount(clock[mask].astype(int), weights=local, minlength=901)
        mass = gaussian_filter1d(mass, sigma=1, mode="reflect")
        return {int(t): float(mass[t]) for t in np.flatnonzero(mass)}

    def predict_proba(
        self,
        yardline_100: float,
        *,
        game_date: date,
        weather: GameWeather = UNKNOWN_WEATHER,
        intended_punter_id: str | None = None,
        quarter_seconds_remaining: int | None = None,
        quarter: int | None = None,
        include_clock: bool = True,
    ) -> dict[PuntTransition, float]:
        """Joint punt law, including qualified game-clock consumption by default.

        Supply the pre-snap quarter clock for clamping and period-end status.
        Unknown timing requires controller resolution; it is never a zero duration.
        include_clock=False returns the physical marginal for scoring/inspection.
        """
        if quarter_seconds_remaining is not None and (
            isinstance(quarter_seconds_remaining, bool)
            or not isinstance(quarter_seconds_remaining, (int, np.integer))
            or not 1 <= quarter_seconds_remaining <= 900
        ):
            raise ValueError("quarter_seconds_remaining must be an integer in 1..900")
        weights = self._weights(yardline_100, game_date, weather, intended_punter_id,
                                quarter, quarter_seconds_remaining)
        _, _, _, net, groups, _, _ = self._arrays
        atoms: dict[PuntTransition, float] = {}
        for key, mask in groups.items():
            event, possession, points, stopped, _ = key
            timing = self._timing_law(key, weights)
            clock_law = _clamp_clock(timing, quarter_seconds_remaining) if include_clock else {None: 1.0}
            if points or event == "touchback":
                spots = [(None if points else 80, float(weights[mask].sum()))]
            else:
                endpoint = yardline_100 - net[mask]
                field = endpoint if possession == "kicking" else 100 - endpoint
                indices = np.clip(np.rint(field), 1, 99).astype(int) - 1
                mass = np.bincount(indices, weights=weights[mask], minlength=99)
                smoothed = gaussian_filter1d(mass, sigma=2, mode="reflect")
                spots = [(spot, float(prob)) for spot, prob in enumerate(smoothed, 1) if prob > 0]
            for seconds, clock_probability in clock_law.items():
                consumed, remaining, ended = seconds, None, None
                if quarter_seconds_remaining is not None and seconds is not None:
                    consumed = min(seconds, quarter_seconds_remaining)
                    remaining = quarter_seconds_remaining - consumed
                    ended = remaining == 0
                for spot, probability in spots:
                    state = PuntTransition(event, possession, spot, points, consumed,
                                           False if stopped or ended else None, remaining, ended)
                    atoms[state] = atoms.get(state, 0.0) + probability * clock_probability
        total = sum(atoms.values())
        return {state: probability / total for state, probability in atoms.items()}

    def sample(self, yardline_100: float, *, rng: np.random.Generator, **kwargs) -> PuntTransition:
        """Draw one complete transition with a caller-owned random generator."""
        law = self.predict_proba(yardline_100, **kwargs)
        states = list(law)
        return states[int(rng.choice(len(states), p=list(law.values())))]
