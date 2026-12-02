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

from .model import UNKNOWN_WEATHER, weather_terms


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


@dataclass
class PuntModel:
    """Smoothed empirical joint law, with a frozen, shrunk punter-specific history."""

    history_through: date
    donors: list[dict]
    use_weather: bool = True
    use_history: bool = True

    @classmethod
    def load(cls, path: Path | None = None) -> PuntModel:
        source = files(__package__).joinpath("punt_model.json") if path is None else path
        artifact = json.loads(source.read_text(encoding="utf-8"))
        if artifact["schema_version"] != 1:
            raise ValueError("Unsupported punt model version")
        return cls(date.fromisoformat(artifact["history_through"]), artifact["donors"])

    @cached_property
    def _arrays(self) -> tuple:
        starts = np.asarray([d["start"] for d in self.donors])
        weather = np.asarray([d["weather"] for d in self.donors])
        punters = np.asarray([d["punter"] for d in self.donors], dtype=object)
        net = np.asarray([d["net"] for d in self.donors])
        keys = [(d["outcome"], d["possession"], d["points"]) for d in self.donors]
        groups = {key: np.asarray([k == key for k in keys]) for key in dict.fromkeys(keys)}
        return starts, weather, punters, net, groups

    def predict_proba(
        self,
        yardline_100: float,
        *,
        game_date: date,
        weather: GameWeather = UNKNOWN_WEATHER,
        intended_punter_id: str | None = None,
    ) -> dict[PuntTransition, float]:
        """Return a normalized joint distribution conditional on a valid, penalty-free punt.

        Use only after the snapshot cutoff. Unknown punters use the population law.
        Non-scoring punts require a subsequent same-half possession observation in training.
        """
        if not np.isfinite(yardline_100) or not 0 < yardline_100 < 100:
            raise ValueError("yardline_100 must be finite and strictly between 0 and 100")
        if game_date <= self.history_through:
            raise ValueError(f"Game date must follow the model's history through {self.history_through}")
        encoded = np.asarray(weather_terms(weather))
        starts, historical_weather, punters, net, groups = self._arrays
        log_weights = -0.5 * ((starts - yardline_100) / 12) ** 2
        if self.use_weather:
            # Broad similarity terms: 10mph wind, 20F temperature and exposure/precipitation.
            log_weights -= 0.5 * np.sum((historical_weather - encoded) ** 2, axis=1)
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

        atoms: dict[PuntTransition, float] = {}
        for (event, possession, points), mask in groups.items():
            if points or event == "touchback":
                spot = None if points else 80  # NFL punt touchbacks remain at the receiving 20.
                atoms[PuntTransition(event, possession, spot, points)] = float(weights[mask].sum())
                continue
            # Carry the historical net displacement to this input field position.
            endpoint = yardline_100 - net[mask]
            spots = endpoint if possession == "kicking" else 100 - endpoint
            indices = np.clip(np.rint(spots), 1, 99).astype(int) - 1
            mass = np.bincount(indices, weights=weights[mask], minlength=99)
            smoothed = gaussian_filter1d(mass, sigma=2, mode="reflect")
            for spot, probability in enumerate(smoothed, 1):
                if probability > 0:
                    atoms[PuntTransition(event, possession, spot, points)] = float(probability)
        total = sum(atoms.values())
        return {state: probability / total for state, probability in atoms.items()}

    def sample(self, yardline_100: float, *, rng: np.random.Generator, **kwargs) -> PuntTransition:
        """Draw one complete transition with a caller-owned random generator."""
        law = self.predict_proba(yardline_100, **kwargs)
        states = list(law)
        return states[int(rng.choice(len(states), p=list(law.values())))]
