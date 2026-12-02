"""Monotone distance curve with weather, game clock and historical kicker offsets."""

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
CLOCK_TERMS = ("regulation_elapsed", "late_first_half", "late_regulation", "overtime")
NO_CLOCK = (0.0,) * len(CLOCK_TERMS)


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


def clock_terms(quarter: float | None, quarter_seconds_remaining: float | None) -> tuple[float, ...]:
    if quarter is None and quarter_seconds_remaining is None:
        return NO_CLOCK
    if quarter is None or quarter_seconds_remaining is None:
        raise ValueError("Supply both quarter and quarter_seconds_remaining")
    if quarter < 1 or quarter % 1 != 0:
        raise ValueError("Quarter must be a positive integer")
    if not 0 <= quarter_seconds_remaining <= 900:
        raise ValueError("Quarter seconds remaining must be between 0 and 900")

    if quarter >= 5:
        return (0.0, 0.0, 0.0, 1.0)
    elapsed = (quarter * 900 - quarter_seconds_remaining - 1800) / 1800
    late = max(0.0, 1 - quarter_seconds_remaining / 120)
    return (elapsed, late if quarter == 2 else 0.0, late if quarter == 4 else 0.0, 0.0)


class FieldGoalCurve(MonotoneFieldGoal):
    """Extend the existing distance spline with additive game context."""

    def __init__(self, *, include_clock: bool = True) -> None:
        super().__init__("none")
        self.context_terms = WEATHER_TERMS + CLOCK_TERMS if include_clock else WEATHER_TERMS
        self.features_.extend(self.context_terms)
        self.term_names.extend(self.context_terms)

    def design(self, frame: pd.DataFrame) -> np.ndarray:
        # The parent validates its declared features and builds the distance ramps.
        return np.column_stack((super().design(frame), frame[list(self.context_terms)].to_numpy(float)))


@dataclass(frozen=True)
class FieldGoalModel:
    """Fitted snapshot for use after its history cutoff."""

    history_through: date
    coefficients: tuple[float, ...]
    kicker_offsets: dict[str, float]

    def __post_init__(self) -> None:
        if len(self.coefficients) == len(FieldGoalCurve(include_clock=False).term_names):
            object.__setattr__(self, "coefficients", self.coefficients + NO_CLOCK)

    @classmethod
    def load(cls, path: Path | None = None) -> FieldGoalModel:
        source = files(__package__).joinpath("model.json") if path is None else path
        artifact = json.loads(source.read_text(encoding="utf-8"))
        version = artifact["schema_version"]
        if version not in {1, 2}:
            raise ValueError("Unsupported field-goal model version")
        curve = FieldGoalCurve(include_clock=version == 2)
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
        quarter: int | None = None,
        quarter_seconds_remaining: float | None = None,
    ) -> float:
        """Return P(make | ordinary, valid FG attempt), counting blocks as misses."""
        if game_date <= self.history_through:
            raise ValueError(f"Game date must follow the model's history through {self.history_through}")
        field = distance_yards - DEFAULT_DISTANCE_ADD_YARDS
        clock = clock_terms(quarter, quarter_seconds_remaining)
        frame = pd.DataFrame(
            [(field, *weather_terms(weather), *clock)], columns=("yardline_100", *WEATHER_TERMS, *CLOCK_TERMS)
        )
        logit = (FieldGoalCurve().design(frame) @ self.coefficients)[0]
        offset = self.kicker_offsets.get(intended_kicker_id, 0.0) if intended_kicker_id is not None else 0.0
        return float(expit(logit + offset))
