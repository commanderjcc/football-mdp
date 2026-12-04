"""Fit and evaluate the scrimmage foul hazards on archived nflverse PBP."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from football_transition.core.evaluation import chronological_split, paired_game_bootstrap
from football_transition.tracking import digest, write_json

from .labels import COLUMNS, label_opportunities
from .model import CALLS, LABELS, LEVELS, SAFETY_CUTS, SAFETY_FAMILIES, Stage, safety_bin

PBP_RELEASE = "https://github.com/nflverse/nflverse-data/releases/download/pbp/"
CANDIDATES = {"cells_50": 50, "cells_200": 200, "logit_0.1": 0.1, "logit_1": 1.0}


def stage_data(frame: pd.DataFrame, stage: Stage) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    presnap = frame.family.str.contains("_presnap_").to_numpy()
    mask = np.ones(len(frame), dtype=bool) if stage == "presnap" else ~presnap
    rows = frame.loc[mask]
    features = np.asarray(rows.context.tolist(), dtype=int)
    if stage == "live":
        calls = np.asarray([CALLS.index(call) for call in rows.call], dtype=int)
        features = np.column_stack((features, calls))
    families = rows.family.where(presnap[mask], "none") if stage == "presnap" else rows.family
    targets = np.asarray([LABELS[stage].index(family) for family in families], dtype=int)
    return features, targets, mask


def fit(frame: pd.DataFrame, stage: Stage, candidate: str) -> np.ndarray:
    features, targets, _ = stage_data(frame, stage)
    levels = LEVELS[stage]
    classes = len(LABELS[stage])
    grid = np.indices(levels).reshape(len(levels), -1).T
    totals = np.bincount(targets, minlength=classes)
    prior = (totals + 0.5) / (totals.sum() + 0.5 * classes)
    if candidate == "baseline":
        return np.broadcast_to(prior, (*levels, classes))
    strength = CANDIDATES[candidate]
    if candidate.startswith("cells"):
        counts = np.zeros((*levels, classes))
        np.add.at(counts, (*features.T, targets), 1)
        if stage == "live":
            call_counts = counts.sum(axis=(0, 1, 2, 3))
            prior = (call_counts + strength * prior) / (call_counts.sum(axis=-1, keepdims=True) + strength)
        return (counts + strength * prior) / (counts.sum(axis=-1, keepdims=True) + strength)

    def one_hot(rows: np.ndarray) -> np.ndarray:
        return np.column_stack([np.eye(size)[rows[:, i]] for i, size in enumerate(levels)])

    fitted = LogisticRegression(C=strength, max_iter=500, tol=1e-7).fit(one_hot(features), targets)
    probabilities = np.zeros((len(grid), classes))
    probabilities[:, fitted.classes_] = fitted.predict_proba(one_hot(grid))
    # Keep all catalogue families in support, even if absent in a fitting fold.
    probabilities = (len(targets) * probabilities + prior) / (len(targets) + 1)
    return probabilities.reshape(*levels, classes)


def evaluate(
    frame: pd.DataFrame, stage: Stage, model: np.ndarray, baseline: np.ndarray,
) -> dict:
    features, targets, mask = stage_data(frame, stage)
    actual = targets != 0
    probabilities = model[tuple(features.T)]
    reference = baseline[tuple(features.T)]
    indices = np.arange(len(targets))
    model_loss = -np.log(probabilities[indices, targets])
    baseline_loss = -np.log(reference[indices, targets])
    keys = frame[["game_id", "play_id"]].assign(action=stage)
    model_opportunity = np.zeros(len(frame))
    baseline_opportunity = np.zeros(len(frame))
    model_opportunity[mask] = model_loss
    baseline_opportunity[mask] = baseline_loss
    comparison = paired_game_bootstrap(
        keys.assign(joint_nll=model_opportunity), keys.assign(joint_nll=baseline_opportunity)
    )
    predicted = 1 - probabilities[:, 0]
    groups = {
        "home_away": frame.loc[mask, "home"].map({True: "home", False: "away"}),
    }
    if stage == "live":
        groups["offensive_call"] = frame.loc[mask, "call"]
    calibration = {}
    for dimension, labels in groups.items():
        calibration[dimension] = {}
        for name in labels.unique():
            members = labels.eq(name).to_numpy()
            calibration[dimension][name] = {
                "rows": int(members.sum()),
                "observed_flag_rate": float(actual[members].mean()),
                "predicted_flag_rate": float(predicted[members].mean()),
            }
    return {
        "opportunities": len(frame), "stage_rows": len(targets),
        "model_log_loss_per_opportunity": float(model_opportunity.mean()),
        "baseline_log_loss_per_opportunity": float(baseline_opportunity.mean()),
        "model_log_loss_per_stage_row": float(model_loss.mean()),
        "baseline_log_loss_per_stage_row": float(baseline_loss.mean()),
        "model_minus_baseline": {
            "point": comparison["point"], "confidence_interval_95": comparison["confidence_interval_95"],
            "games": comparison["games"], "replicates": comparison["replicates"], "seed": comparison["seed"],
        },
        "calibration": calibration,
    }


def _rates(frame: pd.DataFrame) -> dict:
    presnap = frame.family.str.contains("_presnap_")
    snaps = frame.loc[~presnap]
    flags = frame.loc[frame.flagged]
    return {
        "any_flag_per_opportunity": float(frame.flagged.mean()),
        "presnap_share_of_flags": float(presnap.sum() / len(flags)),
        "declined_only_share_of_flags": float(flags.declined_only.mean()),
        "live_flag_per_dropback": float(snaps.loc[snaps.dropback, "flagged"].mean()),
        "live_flag_per_run": float(snaps.loc[snaps.call.eq("run"), "flagged"].mean()),
        "families": {str(k): int(v) for k, v in flags.family.value_counts().items()},
    }


def end_zone_safety(frame: pd.DataFrame) -> tuple[dict[str, list[float]], dict]:
    """Jeffreys-smoothed share of accepted fouls that were own-end-zone safeties."""
    bins = frame.yardline_100.map(safety_bin)
    rates, counts = {}, {}
    for family in SAFETY_FAMILIES:
        accepted = frame.family.eq(family) & ~frame.declined_only
        rates[family], counts[family] = [], []
        for index in range(len(SAFETY_CUTS)):
            rows = frame.loc[accepted & bins.eq(index)]
            safeties = int(rows.safety.sum())
            rates[family].append((safeties + 0.5) / (len(rows) + 1))
            counts[family].append({"fouls": len(rows), "safeties": safeties})
    return rates, counts


def train(raw_root: Path, output: Path, report: Path) -> None:
    audits = {}
    sources = []

    def load(season: int) -> pd.DataFrame:
        path = raw_root / f"play_by_play_{season}.parquet"
        raw = pd.read_parquet(path, columns=list(COLUMNS))
        if raw.empty or not raw.season.eq(season).all():
            raise ValueError(f"Expected season {season} in {path}")
        if raw.duplicated(["game_id", "play_id"]).any():
            raise ValueError(f"Duplicate PBP keys in {path}")
        frame, audits[str(season)] = label_opportunities(raw)
        sources.append({"season": season, "url": PBP_RELEASE + path.name, "sha256": digest(path)})
        return frame.assign(season=season)

    development = pd.concat([load(year) for year in (2021, 2022, 2023, 2024)], ignore_index=True)
    fitting = development.loc[development.season.lt(2024)]
    validation = development.loc[development.season.eq(2024)]
    stages: tuple[Stage, ...] = ("presnap", "live")
    selected, frozen, baselines, validation_scores = {}, {}, {}, {}
    for stage in stages:
        features, targets, _ = stage_data(validation, stage)
        tables = {name: fit(fitting, stage, name) for name in CANDIDATES}
        baselines[stage] = fit(fitting, stage, "baseline")
        validation_scores[stage] = {
            name: float(-np.log(table[(*features.T, targets)]).mean())
            for name, table in {**tables, "baseline": baselines[stage]}.items()
        }
        selected[stage] = min(tables, key=validation_scores[stage].__getitem__)
        frozen[stage] = tables[selected[stage]]

    # The fixed recipe and 2021–23 estimates are in hand before reading 2025.
    test = load(2025)
    chronological_split(pd.concat([development, test], ignore_index=True))
    holdout = {stage: evaluate(test, stage, frozen[stage], baselines[stage]) for stage in stages}

    safety_rates, safety_counts = end_zone_safety(development)
    dpi_counts = development.dpi_yards.dropna().round().astype(int).value_counts().sort_index()
    shipped = {
        "schema_version": 2,
        "fit_seasons": [2021, 2022, 2023, 2024],
        "sources": sources[:-1],
        "selected": selected,
        "labels": LABELS,
        "home_share": float(development.home.mean()),
        "dpi_yards": {int(k): float(v / dpi_counts.sum()) for k, v in dpi_counts.items()},
        "end_zone_safety": {"cuts": list(SAFETY_CUTS), "rates": safety_rates},
        "tables": {
            stage: fit(development, stage, selected[stage]).reshape(-1, len(LABELS[stage])).tolist()
            for stage in stages
        },
    }
    write_json(output, shipped)
    write_json(report, {
        "sources": sources, "cohort_audits": audits, "selected": selected,
        "development_rates": _rates(development), "holdout_rates": _rates(test),
        "validation_log_loss_per_stage_row": validation_scores, "holdout_2025": holdout,
        "artifact_fit_opportunities": len(development), "artifact_fit_dpi_yards": int(dpi_counts.sum()),
        "end_zone_safety": {
            "cuts_yards_to_own_goal": list(SAFETY_CUTS), "rates": safety_rates,
            "fit_counts": safety_counts, "holdout_2025_counts": end_zone_safety(test)[1],
        },
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    train(args.raw_root, args.output, args.report)


if __name__ == "__main__":
    main()
