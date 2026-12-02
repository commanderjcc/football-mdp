"""Fit a field-goal snapshot and compare it with matched chronological controls."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from football_transition.explainable.evaluation import paired_game_bootstrap
from football_transition.explainable.field_goal import MonotoneFieldGoal
from football_transition.explainable.tracking import digest, write_json
from football_transition.mdp_optimized.weather.nflverse_game_weather import game_weather

from .model import (
    CLOCK_TERMS,
    DEFAULT_DISTANCE_ADD_YARDS,
    WEATHER_TERMS,
    FieldGoalCurve,
    clock_terms,
    weather_terms,
)

PBP_RELEASE = "https://github.com/nflverse/nflverse-data/releases/download/pbp/"
KICKER_PRECISION = 16
COLUMNS = [
    "season", "game_date", "game_id", "play_id", "play_type", "field_goal_result",
    "yardline_100", "play_deleted", "desc", "kicker_player_id",
    "roof", "temp", "wind", "weather", "qtr", "quarter_seconds_remaining",
]


def prepare_attempts(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep ordinary, counted attempts with known results, including blocked kicks."""
    # nflverse classifies nullified snaps as no_play while kicks that stand
    # can retain the field_goal type and carry a penalty on the same record.
    eligible = (
        raw.play_type.eq("field_goal")
        & raw.field_goal_result.isin(["made", "missed", "blocked"])
        & raw.yardline_100.between(0.01, 99.99)
        & raw.play_deleted.fillna(0).eq(0)
        & ~raw.desc.fillna("").str.contains(r"fair.?catch kick|free kick", flags=re.IGNORECASE)
    )
    attempts = raw.loc[eligible].copy()
    if attempts.duplicated(["game_id", "play_id"]).any() or attempts.game_date.isna().any():
        raise ValueError("Require unique game/play keys and a date for every attempt")
    attempts["game_date"] = pd.to_datetime(attempts.game_date).dt.date
    attempts["made"] = attempts.field_goal_result.eq("made").astype(int)
    attempts["kicker_player_id"] = attempts.kicker_player_id.astype("string").str.strip().replace("", pd.NA)
    encoded = [
        weather_terms(game_weather(roof=roof, temp=temp, wind=wind, weather=weather))
        for roof, temp, wind, weather in attempts[["roof", "temp", "wind", "weather"]].itertuples(
            index=False, name=None
        )
    ]
    attempts[list(WEATHER_TERMS)] = pd.DataFrame(encoded, columns=WEATHER_TERMS, index=attempts.index)
    clock_values = [
        clock_terms(quarter, seconds) if pd.notna(quarter) and pd.notna(seconds) else clock_terms(None, None)
        for quarter, seconds in attempts[["qtr", "quarter_seconds_remaining"]].itertuples(index=False, name=None)
    ]
    attempts[list(CLOCK_TERMS)] = pd.DataFrame(clock_values, columns=CLOCK_TERMS, index=attempts.index)
    return attempts


def fit_offsets(training: pd.DataFrame, logits: np.ndarray) -> dict[str, float]:
    """Estimate the existing kicker study's precision-16 MAP offset on context-adjusted log odds."""
    def gradient(offset: float, eta: np.ndarray, made: np.ndarray) -> float:
        return float((expit(eta + offset) - made).sum() + KICKER_PRECISION * offset)

    offsets = {}
    for actor, rows in training.assign(logit=logits).groupby("kicker_player_id"):
        bound = len(rows) / KICKER_PRECISION + 1
        offsets[str(actor)] = brentq(gradient, -bound, bound, args=(rows.logit.to_numpy(), rows.made.to_numpy()))
    return offsets


def score(frame: pd.DataFrame, logits: np.ndarray) -> tuple[dict, pd.DataFrame]:
    outcome = frame.made.to_numpy()
    probabilities = expit(logits)
    losses = frame[["game_id", "play_id"]].assign(
        action="field_goal", joint_nll=np.logaddexp(0, logits) - outcome * logits
    )
    metrics = {
        "log_loss": float(losses.joint_nll.mean()),
        "brier": float(np.mean((probabilities - outcome) ** 2)),
        "mean_probability": float(probabilities.mean()),
    }
    return metrics, losses


def train(raw_root: Path, output: Path, first_season: int, last_season: int) -> None:
    if first_season >= last_season:
        raise ValueError("Provide at least two seasons for the chronological comparison")

    sources = []
    seasons = []
    for season in range(first_season, last_season + 1):
        path = raw_root / f"play_by_play_{season}.parquet"
        raw = pd.read_parquet(path, columns=COLUMNS)
        if raw.empty or not raw.season.eq(season).all():
            raise ValueError(f"Expected only season {season} in {path}")
        part = prepare_attempts(raw)
        if part.empty:
            raise ValueError(f"No eligible field goals in season {season}")
        seasons.append(part)
        sources.append({"season": season, "url": PBP_RELEASE + path.name, "sha256": digest(path)})

    training = pd.concat(seasons[:-1], ignore_index=True)
    holdout = seasons[-1]
    if training.game_date.max() >= holdout.game_date.min() or set(training.game_id) & set(holdout.game_id):
        raise ValueError("Holdout games must follow all fitting games")

    distance = MonotoneFieldGoal().fit(training)
    weather = FieldGoalCurve(include_clock=False).fit(training)
    offsets = fit_offsets(training, weather.design(training) @ weather.coef_)
    weather_logits = weather.design(holdout) @ weather.coef_
    clock = FieldGoalCurve().fit(training)
    clock_offsets = fit_offsets(training, clock.design(training) @ clock.coef_)
    historical = holdout.kicker_player_id.map(clock_offsets)
    controls = {
        "distance": distance.design(holdout) @ distance.coef_,
        "distance_weather": weather_logits,
        "distance_weather_history": weather_logits + holdout.kicker_player_id.map(offsets).fillna(0).to_numpy(float),
        "distance_weather_history_clock": clock.design(holdout) @ clock.coef_ + historical.fillna(0).to_numpy(float),
    }
    benchmark = {}
    scores = {}
    for name, logits in controls.items():
        benchmark[name], scores[name] = score(holdout, logits)

    comparisons = {}
    for candidate, control in (("distance_weather", "distance"),
                               ("distance_weather_history", "distance"),
                               ("distance_weather_history", "distance_weather"),
                               ("distance_weather_history_clock", "distance_weather_history"),
                               ("distance_weather_history_clock", "distance")):
        comparison = paired_game_bootstrap(scores[candidate], scores[control])
        comparisons[f"{candidate}_minus_{control}"] = {
            "log_loss_difference": comparison["point"],
            "game_bootstrap_95_interval": comparison["confidence_interval_95"],
        }

    # Refit only after recording the chronological comparison. The shipped snapshot
    # uses every included season, and its date guard matches the new cutoff.
    full = pd.concat(seasons, ignore_index=True)
    fitted = FieldGoalCurve().fit(full)
    observed_distance = full.yardline_100 + DEFAULT_DISTANCE_ADD_YARDS
    write_json(output, {
        "schema_version": 2,
        "history_through": full.game_date.max().isoformat(),
        "fit_attempts": len(full),
        "fit_distance_support_yards": [float(observed_distance.min()), float(observed_distance.max())],
        "coefficients": dict(zip(fitted.term_names, fitted.coef_.tolist(), strict=True)),
        "kicker_offsets": fit_offsets(full, fitted.design(full) @ fitted.coef_),
        "sources": sources,
        "holdout": {
            "season": last_season,
            "training_attempts": len(training),
            "attempts": len(holdout),
            "games": int(holdout.game_id.nunique()),
            "blocks": int(holdout.field_goal_result.eq("blocked").sum()),
            "attempts_with_known_kicker_history": int(historical.notna().sum()),
            "observed_make_rate": float(holdout.made.mean()),
            "scores": benchmark,
            "comparisons": comparisons,
        },
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-season", type=int, default=2018)
    parser.add_argument("--last-season", type=int, default=2024)
    args = parser.parse_args()
    train(args.raw_root, args.output, args.first_season, args.last_season)
    print(json.dumps(json.loads(args.output.read_text(encoding="utf-8"))["holdout"], indent=2))


if __name__ == "__main__":
    main()
