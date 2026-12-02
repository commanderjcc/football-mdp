"""Monotone distance curve with game weather and a shrunk historical kicker offset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from football_transition.explainable.field_goal import MonotoneFieldGoal
from football_transition.mdp_optimized.weather.nflverse_game_weather import GameWeather

# Ten yards to the uprights and a typical eight-yard hold behind the line.
DEFAULT_DISTANCE_ADD_YARDS = 18
WEATHER_TERMS = (
    "sheltered", "wind_per_10mph_above_10", "temperature_per_20f_above_60", "precipitation_reported",
)
UNKNOWN_WEATHER = GameWeather("unknown")


def weather_terms(weather: GameWeather) -> tuple[float, ...]:
    if weather.exposure == "sheltered":
        return (1.0, 0.0, 0.0, 0.0)
    if weather.exposure == "unknown":
        return (0.0, 0.0, 0.0, 0.0)
    if weather.exposure != "exposed":
        raise ValueError("Exposure must be exposed, sheltered or unknown")

    wind, temperature = weather.wind_mph, weather.temperature_f
    if wind is not None and not 0 <= wind <= 150:
        raise ValueError("Wind must be in mph, between 0 and 150")
    if temperature is not None and not -60 <= temperature <= 140:
        raise ValueError("Temperature must be in °F, between -60 and 140")
    return (
        0.0,
        (wind - 10) / 10 if wind is not None else 0.0,
        (temperature - 60) / 20 if temperature is not None else 0.0,
        float(weather.rain_reported is True or weather.snow_reported is True),
    )


class WeatherCurve(MonotoneFieldGoal):
    """Extend the existing constrained distance spline with additive weather terms."""

    def __init__(self) -> None:
        super().__init__("none")
        self.features_.extend(WEATHER_TERMS)
        self.term_names.extend(WEATHER_TERMS)

    def design(self, frame: pd.DataFrame) -> np.ndarray:
        # The parent validates its declared features and builds the distance ramps.
        return np.column_stack((super().design(frame), frame[list(WEATHER_TERMS)].to_numpy(float)))


@dataclass(frozen=True)
class FieldGoalModel:
    """Fitted snapshot for use after its history cutoff."""

    history_through: date
    coefficients: tuple[float, ...]
    kicker_offsets: dict[str, float]

    @classmethod
    def load(cls, path: Path | None = None) -> FieldGoalModel:
        source = files(__package__).joinpath("model.json") if path is None else path
        artifact = json.loads(source.read_text(encoding="utf-8"))
        if artifact["schema_version"] != 1:
            raise ValueError("Unsupported field-goal model version")
        curve = WeatherCurve()
        coefficients = tuple(artifact["coefficients"][term] for term in curve.term_names)
        return cls(
            date.fromisoformat(artifact["history_through"]),
            coefficients,
            artifact["kicker_offsets"],
        )

    def predict_proba(
        self,
        distance_yards: float,
        *,
        game_date: date,
        weather: GameWeather = UNKNOWN_WEATHER,
        intended_kicker_id: str | None = None,
    ) -> float:
        """Return P(make | ordinary, valid FG attempt), counting blocks as misses."""
        if game_date <= self.history_through:
            raise ValueError(f"Game date must follow the model's history through {self.history_through}")
        field = distance_yards - DEFAULT_DISTANCE_ADD_YARDS
        frame = pd.DataFrame(
            [(field, *weather_terms(weather))], columns=("yardline_100", *WEATHER_TERMS)
        )
        logit = (WeatherCurve().design(frame) @ self.coefficients)[0]
        offset = self.kicker_offsets.get(intended_kicker_id, 0.0) if intended_kicker_id is not None else 0.0
        return float(expit(logit + offset))
