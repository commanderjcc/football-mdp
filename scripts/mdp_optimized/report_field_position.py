"""Score the fixed field-position comparison from local nflverse PBP archives."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from football_transition.explainable.data import action_support
from football_transition.mdp_optimized.field_position.chronological_endpoints import (
    ORDINARY_ACTIONS,
    PBP_COLUMNS,
    ordinary_play_outcomes,
)

TRAIN_SEASONS = (2021, 2022, 2023)
HOLDOUT_SEASON = 2024
BAND_EDGES = (0, 5, 10, 20, 50, 80, 95, 99)


def coordinate_check(raw: pd.DataFrame, cohort: pd.DataFrame) -> dict:
    """Verify the numeric coordinate with nflverse's independently exposed spot text."""
    spot = (cohort[["source_row", "posteam", "defteam", "yardline_100"]]
            .join(raw.yrdln.reset_index(drop=True), on="source_row"))
    parsed = spot.yrdln.str.extract(r"^(?:([A-Z]{2,3}) )?(\d{1,2})$")
    team, number = parsed[0], pd.to_numeric(parsed[1])
    own = team.eq(spot.posteam) & spot.posteam.notna()
    opponent = team.eq(spot.defteam) & spot.defteam.notna()
    expected = number.where(opponent).mask(own, 100 - number).mask(number.eq(50), 50)
    comparable = expected.notna() & spot.yardline_100.notna()
    return {
        "comparable": int(comparable.sum()), "unavailable": int((~comparable).sum()),
        "mismatches": int((comparable & expected.ne(spot.yardline_100)).sum()),
    }


def score(train: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    """Fit both models on the same rows and return paired losses on matched holdout rows."""
    train = train.loc[train.target.notna()].copy()
    scored = holdout.loc[holdout.target.notna()].copy()
    for frame in (train, scored):
        frame["field_band"] = pd.cut(frame.yardline_100, BAND_EDGES, labels=False)
    for action in ORDINARY_ACTIONS:
        fit = train.loc[train.action.eq(action)]
        seen = scored.loc[scored.action.eq(action)]
        support = pd.Index([label for label in action_support(action)
                            if not label.startswith("penalty|")])
        counts = fit.target.value_counts().reindex(support, fill_value=0).to_numpy()
        baseline = (counts + 0.5) / (counts.sum() + 0.5 * len(support))
        band_counts = (pd.crosstab(fit.field_band, fit.target)
                       .reindex(index=range(len(BAND_EDGES) - 1), columns=support, fill_value=0)
                       .to_numpy())
        feature = (band_counts + 50 * baseline) / (band_counts.sum(axis=1, keepdims=True) + 50)
        target_index = support.get_indexer(seen.target)
        if (target_index < 0).any():
            raise ValueError("A holdout target lies outside the fixed action support")
        band_index = seen.field_band.to_numpy(dtype=int)
        classes = support.str.split("|").str[0]
        event_mask = classes.to_numpy() == seen.event.to_numpy()[:, None]
        scored.loc[seen.index, "baseline_joint"] = -np.log(baseline[target_index])
        scored.loc[seen.index, "field_joint"] = -np.log(feature[band_index, target_index])
        scored.loc[seen.index, "baseline_event"] = -np.log(event_mask @ baseline)
        scored.loc[seen.index, "field_event"] = -np.log((event_mask * feature[band_index]).sum(axis=1))
    return scored


def paired_summary(rows: pd.DataFrame, games: pd.Index, draws: np.ndarray) -> dict:
    summary = {"plays": len(rows), "games": int(rows.game_id.nunique())}
    counts = rows.game_id.value_counts().reindex(games, fill_value=0).to_numpy()
    denominators = counts[draws].sum(axis=1)
    nonempty = denominators > 0
    for metric in ("joint", "event"):
        baseline = rows[f"baseline_{metric}"]
        field = rows[f"field_{metric}"]
        difference = field - baseline
        by_game = difference.groupby(rows.game_id).sum().reindex(games, fill_value=0).to_numpy()
        replicates = by_game[draws[nonempty]].sum(axis=1) / denominators[nonempty]
        summary[metric] = {
            "action_only": float(baseline.mean()) if len(rows) else None,
            "action_and_field": float(field.mean()) if len(rows) else None,
            "difference": float(difference.mean()) if len(rows) else None,
            "ci95": np.percentile(replicates, [2.5, 97.5]).tolist() if nonempty.any() else None,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_directory", type=Path)
    args = parser.parse_args()
    cohorts, audit = {}, {}
    for season in (*TRAIN_SEASONS, HOLDOUT_SEASON):
        path = args.raw_directory / f"play_by_play_{season}.parquet"
        columns = set(pq.read_schema(path).names)
        raw = pd.read_parquet(path, columns=[name for name in PBP_COLUMNS if name in columns])
        cohort, counts = ordinary_play_outcomes(raw)
        if not raw.season.eq(season).all():
            raise ValueError(f"Unexpected season in {path.name}")
        with path.open("rb") as source:
            sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        cohorts[season] = cohort
        audit[season] = {
            "sha256": sha256, "raw_rows": len(raw), "games": int(raw.game_id.nunique()),
            "chronology": counts["chronology"], "disposition": counts["disposition"],
            "endpoints": counts["endpoints"], "coordinate_check": coordinate_check(raw, cohort),
            "events": cohort.event.fillna("unknown").value_counts().to_dict(),
            "turnovers_with_positive_return_yards": int(
                ((cohort.is_interception | cohort.is_fumble_lost) & cohort.return_yards.gt(0)).sum()),
        }

    train = pd.concat([cohorts[season] for season in TRAIN_SEASONS], ignore_index=True)
    holdout = cohorts[HOLDOUT_SEASON]
    scored = score(train, holdout)
    games = pd.Index(sorted(holdout.game_id.unique()))
    draws = np.random.default_rng(20241201).integers(len(games), size=(2000, len(games)))
    groups = {
        "all": pd.Series(True, index=holdout.index),
        "run": holdout.action.eq("run"), "dropback": holdout.action.eq("dropback"),
        "opponent_20_or_closer": holdout.yardline_100.le(20).fillna(False),
        "own_10_or_closer": holdout.yardline_100.ge(90).fillna(False),
        "sack": holdout.is_sack, "scramble": holdout.is_scramble,
        "interception": holdout.is_interception, "fumble_lost": holdout.is_fumble_lost,
    }
    results = {}
    for group, mask in groups.items():
        matched = scored.loc[mask.reindex(scored.index)]
        results[group] = paired_summary(matched, games, draws) | {"cohort": int(mask.sum())}
    print(json.dumps({"seasons": audit, "holdout": results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
