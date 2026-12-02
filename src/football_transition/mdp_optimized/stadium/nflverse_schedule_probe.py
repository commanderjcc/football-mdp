"""Reproduce the fixed 2021–2023 / 2024 stadium ablation from local archives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from football_transition.explainable.data import RAW_COLUMNS, action_support, prepare_frame
from football_transition.explainable.evaluation import paired_game_bootstrap
from football_transition.explainable.tracking import digest
from football_transition.mdp_optimized.stadium.nflverse_schedule import (
    SCHEDULE_COLUMNS,
    STADIUM_FEATURES,
    add_stadium_features,
)

FIT_SEASONS = (2021, 2022, 2023)
HOLDOUT_SEASON = 2024
FIELD_EDGES = (0, 10, 20, 40, 60, 80, 100)
SUPPORT_MIX = 0.001
KEYS = ["game_id", "play_id"]
EXCLUDED_FLAGS = ("penalty", "play_deleted", "qb_kneel", "qb_spike", "two_point_attempt",
                  "extra_point_attempt", "punt_attempt", "field_goal_attempt", "kickoff_attempt")


def _physical_plays(raw: pd.DataFrame) -> pd.Series:
    return (
        raw.play_type.isin(["run", "pass"])
        & ~raw[list(EXCLUDED_FLAGS)].eq(1).any(axis=1)
        & ~raw.play_type_nfl.isin(["PENALTY", "PAT2", "XP_KICK", "FIELD_GOAL", "PUNT", "KICK_OFF", "FREE_KICK"])
    )


def _source_audit(raw: pd.DataFrame, schedule: pd.DataFrame) -> dict:
    games = raw[list(SCHEDULE_COLUMNS)].drop_duplicates()
    common = games.merge(schedule, on="game_id", suffixes=("_pbp", "_schedule"), how="outer",
                         validate="one_to_one", indicator=True)
    matched = common.loc[common._merge.eq("both")]
    fields = {}
    for field in SCHEDULE_COLUMNS[1:]:
        pbp = matched[f"{field}_pbp"].astype("string").str.strip().str.lower().replace("", pd.NA)
        game = matched[f"{field}_schedule"].astype("string").str.strip().str.lower().replace("", pd.NA)
        fields[field] = {
            "missing_pbp": int(pbp.isna().sum()),
            "missing_schedule": int(game.isna().sum()),
            "missing_both": int((pbp.isna() & game.isna()).sum()),
            "different_when_both_present": int(pbp.ne(game).sum()),
        }
    return {"matched_games": len(matched), "pbp_only_games": int(common._merge.eq("left_only").sum()),
            "schedule_only_games": int(common._merge.eq("right_only").sum()), "fields_on_matched_games": fields}


def _season(path: Path, schedule: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    columns = sorted(set(RAW_COLUMNS) | set(SCHEDULE_COLUMNS) | set(EXCLUDED_FLAGS))
    raw = pd.read_parquet(path, columns=columns)
    source = _source_audit(raw, schedule)
    # The existing outcome labeler may need the following physical record to recover a turnover endpoint.
    outcomes, _ = prepare_frame(raw)
    plays = add_stadium_features(raw.loc[_physical_plays(raw)], schedule)
    labels = outcomes[KEYS + ["action", "target"]]
    plays = plays.merge(labels, on=KEYS, how="left", validate="one_to_one")
    scored = plays.action.isin(["run", "dropback"]) & plays.target.notna()
    groups = {"sacks": plays.sack.eq(1), "scrambles": plays.qb_scramble.eq(1),
              "turnovers": plays.interception.eq(1) | plays.fumble_lost.eq(1)}
    cohort = {name: {"physical": int(mask.sum()), "scored": int((mask & scored).sum())}
              for name, mask in groups.items()}
    return plays.loc[scored, KEYS + ["action", "target", "yardline_100", *STADIUM_FEATURES]].copy(), {
        "pbp_sha256": digest(path), "source": source, "physical_plays": len(plays),
        "scored_plays": int(scored.sum()), "unscored_plays": int((~scored).sum()), "cohort_subsets": cohort,
    }


def _loss(fit: pd.DataFrame, test: pd.DataFrame, columns: list[str], action: str) -> np.ndarray:
    encoder = OneHotEncoder(handle_unknown="ignore")
    model = LogisticRegression(C=1.0, max_iter=500).fit(encoder.fit_transform(fit[columns]), fit.target)
    probabilities = model.predict_proba(encoder.transform(test[columns]))
    target_index = pd.Index(model.classes_).get_indexer(test.target)
    known = target_index >= 0
    observed = np.zeros(len(test))
    observed[known] = probabilities[np.flatnonzero(known), target_index[known]]
    allowed = [target for target in action_support(action) if not target.startswith("penalty|")]
    if not test.target.isin(allowed).all() or not fit.target.isin(allowed).all():
        raise ValueError(f"Unexpected target outside the clean {action} outcome support")
    return -np.log((1 - SUPPORT_MIX) * observed + SUPPORT_MIX / len(allowed))


def _score(fit: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    fit = fit.assign(field_band=pd.cut(fit.yardline_100, FIELD_EDGES, include_lowest=True))
    test = test.assign(field_band=pd.cut(test.yardline_100, FIELD_EDGES, include_lowest=True))
    results = []
    for action in ("run", "dropback"):
        f, t = fit.loc[fit.action.eq(action)], test.loc[test.action.eq(action)]
        results.append(t.assign(baseline_nll=_loss(f, t, ["field_band"], action),
                                stadium_nll=_loss(f, t, ["field_band", *STADIUM_FEATURES], action)))
    return pd.concat(results, ignore_index=True)


def _summary(scored: pd.DataFrame) -> dict:
    keys = KEYS + ["action"]
    baseline = scored[keys + ["baseline_nll"]].rename(columns={"baseline_nll": "joint_nll"})
    stadium = scored[keys + ["stadium_nll"]].rename(columns={"stadium_nll": "joint_nll"})
    interval = paired_game_bootstrap(stadium, baseline)
    return {"plays": len(scored), "games": int(scored.game_id.nunique()),
            "baseline_nll": float(baseline.joint_nll.mean()), "stadium_nll": float(stadium.joint_nll.mean()),
            "stadium_minus_baseline_nll": interval["point"],
            "game_bootstrap_ci95": interval["confidence_interval_95"]}


def run(raw_dir: Path, schedules_path: Path) -> dict:
    schedule = pd.read_csv(schedules_path, usecols=SCHEDULE_COLUMNS)
    frames, audits = {}, {}
    for season in (*FIT_SEASONS, HOLDOUT_SEASON):
        frames[season], audits[season] = _season(raw_dir / f"play_by_play_{season}.parquet",
                                                schedule.loc[schedule.season.eq(season)])
    fit = pd.concat([frames[season] for season in FIT_SEASONS], ignore_index=True)
    scored = _score(fit, frames[HOLDOUT_SEASON])
    by_category = {}
    for column in ("action", *STADIUM_FEATURES):
        categories = {}
        for label in sorted(set(fit[column]) | set(scored[column])):
            fit_rows = fit.loc[fit[column].eq(label)]
            rows = scored.loc[scored[column].eq(label)]
            no_holdout = {"plays": 0, "games": 0, "baseline_nll": None, "stadium_nll": None,
                          "stadium_minus_baseline_nll": None, "game_bootstrap_ci95": None}
            categories[label] = {"fit_plays": len(fit_rows), "fit_games": int(fit_rows.game_id.nunique()),
                                 **(_summary(rows) if len(rows) else no_holdout)}
        by_category[column] = categories
    return {"fit_seasons": FIT_SEASONS, "holdout_season": HOLDOUT_SEASON,
            "schedule_sha256": digest(schedules_path), "season_audit": audits,
            "fit_plays": len(fit), "fit_games": int(fit.game_id.nunique()),
            "holdout": _summary(scored), "holdout_subsets": by_category}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.raw_dir, args.schedule), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
