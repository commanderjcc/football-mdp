"""Reproduce the fixed 2022 BDB defensive action study from local source files."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.explainable.tracking import digest, write_json
from football_transition.mdp_optimized.defensive_actions.bdb_ngs_chart_rules import (
    ACTIONS,
    BDB_KEY,
    PLAY_KEY,
    defensive_evidence,
    initial_rush_evidence,
    observed_stratum,
)

BDB_MIRROR = (
    "https://huggingface.co/datasets/ameau01/Big-Data-Bowl-2025/resolve/"
    "65a26f59784b8632ccb3c8cb45dcb4cb167b9480/big-data-bowl-data/"
)
NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download/"
BDB_TERMS = "https://www.kaggle.com/competitions/nfl-big-data-bowl-2025/rules"
NFLVERSE_TERMS = "https://nflverse.nflverse.com/#data"
SOURCES = {
    "plays.csv": (BDB_MIRROR + "plays.csv", "NFL Big Data Bowl 2025 / PFF", BDB_TERMS),
    "player_play.csv": (BDB_MIRROR + "player_play.csv", "NFL Big Data Bowl 2025 / PFF", BDB_TERMS),
    "play_by_play_2022.parquet": (NFLVERSE + "pbp/play_by_play_2022.parquet", "nflverse", NFLVERSE_TERMS),
    "pbp_participation_2022.parquet": (
        NFLVERSE + "pbp_participation/pbp_participation_2022.parquet", "nflverse / NFL NGS", NFLVERSE_TERMS,
    ),
    "ftn_charting_2022.parquet": (
        NFLVERSE + "ftn_charting/ftn_charting_2022.parquet", "FTN Data via nflverse",
        "https://creativecommons.org/licenses/by-sa/4.0/",
    ),
}
STRATA = ("throw", "sack", "scramble", "run", "other_dropback")
REPLICATES = 2000
SEED = 42


def read_evidence(paths: dict[str, Path]) -> pd.DataFrame:
    plays = pd.read_csv(
        paths["plays.csv"], dtype={"gameId": str},
        usecols=[
            *BDB_KEY, "defensiveTeam", "pff_passCoverage", "pff_manZone", "playNullifiedByPenalty",
            "penaltyYards",
        ],
    ).rename(columns=BDB_KEY)
    players = pd.read_csv(
        paths["player_play.csv"], dtype={"gameId": str},
        usecols=[*BDB_KEY, "nflId", "teamAbbr", "wasInitialPassRusher", "penaltyNames", "penaltyYards"],
    ).rename(columns=BDB_KEY)
    pbp = pd.read_parquet(paths["play_by_play_2022.parquet"], columns=[
        *PLAY_KEY, "game_id", "week", "season", "season_type", "play_type",
        "penalty", "play_deleted", "qb_kneel", "qb_spike", "two_point_attempt",
        "extra_point_attempt", "kickoff_attempt", "punt_attempt", "field_goal_attempt",
        "qb_dropback", "pass_attempt", "qb_scramble", "sack", "interception", "fumble_lost",
    ])
    frame = plays.merge(pbp.dropna(subset=PLAY_KEY), on=PLAY_KEY, how="left", validate="one_to_one")
    if not (frame.season.eq(2022) & frame.season_type.eq("REG") & frame.week.between(1, 9)).all():
        raise ValueError("BDB plays must all match 2022 NFL regular-season weeks 1–9")
    if frame.groupby("game_id").week.nunique().gt(1).any() or set(frame.week) != set(range(1, 10)):
        raise ValueError("Expected game-disjoint chronological weeks 1–9")
    player_penalties = players.penaltyNames.notna() | players.penaltyYards.fillna(0).ne(0)
    flagged_plays = players.loc[player_penalties, PLAY_KEY].drop_duplicates().assign(bdb_player_penalty=True)
    frame = frame.merge(flagged_plays, on=PLAY_KEY, how="left", validate="one_to_one")
    frame["bdb_player_penalty"] = frame.bdb_player_penalty.eq(True)
    frame["stratum"] = observed_stratum(frame)
    frame = frame.loc[frame.stratum.notna()].copy()

    ngs = pd.read_parquet(paths["pbp_participation_2022.parquet"], columns=[
        *PLAY_KEY, "defense_man_zone_type", "defense_coverage_type", "number_of_pass_rushers",
        "defenders_in_box", "offense_personnel", "defense_personnel",
    ])
    ftn_keys = {"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"}
    ftn = pd.read_parquet(paths["ftn_charting_2022.parquet"], columns=[
        *ftn_keys, "n_blitzers", "n_pass_rushers",
    ]).rename(columns=ftn_keys)
    rush = initial_rush_evidence(frame, players)
    for observations, keys in [(rush, PLAY_KEY), (ngs, PLAY_KEY), (ftn, ["game_id", "play_id"])]:
        frame = frame.merge(observations.dropna(subset=keys), on=keys, how="left", validate="one_to_one")
    frame["turnover"] = frame.interception.eq(1) | frame.fumble_lost.eq(1)
    return defensive_evidence(frame)


def paired_accuracy(
    games: pd.Series, truth: pd.Series, baseline: pd.Series, feature: pd.Series, *, balanced: bool,
) -> dict:
    """Score paired predictions and resample the within-game totals."""
    target = truth.astype(bool).to_numpy()
    base_correct = baseline.to_numpy() == target
    feature_correct = feature.to_numpy() == target
    scores = pd.DataFrame({"game": games.to_numpy()})
    classes = (True, False) if balanced else (None,)
    for i, label in enumerate(classes):
        members = np.ones(len(target), dtype=bool) if label is None else target == label
        scores[f"n{i}"] = members.astype(int)
        scores[f"base{i}"] = members & base_correct
        scores[f"feature{i}"] = members & feature_correct
    result = {
        "n": len(truth), "games": int(games.nunique()),
        "baseline": None, "feature": None, "gain": None, "gain_ci95": None,
        "valid_bootstrap_draws": 0,
    }
    by_game = scores.groupby("game").sum().to_numpy().reshape(-1, len(classes), 3)
    counts = by_game.sum(axis=0)
    if not (counts[:, 0] > 0).all():
        return result
    base, candidate = (counts[:, 1:] / counts[:, :1]).mean(axis=0)
    result.update(baseline=float(base), feature=float(candidate), gain=float(candidate - base))
    rng = np.random.default_rng(SEED)
    samples = by_game[rng.integers(0, len(by_game), size=(REPLICATES, len(by_game)))].sum(axis=1)
    valid = samples[(samples[:, :, 0] > 0).all(axis=1)]
    result["valid_bootstrap_draws"] = len(valid)
    if len(valid):
        gains = ((valid[:, :, 2] - valid[:, :, 1]) / valid[:, :, 0]).mean(axis=1)
        result["gain_ci95"] = np.quantile(gains, [0.025, 0.975]).tolist()
    return result


def binary_counts(truth: pd.Series, pred: pd.Series) -> dict:
    tp, fp, fn, tn = (
        int((pred & truth).sum()), int((pred & ~truth).sum()),
        int((~pred & truth).sum()), int((~pred & ~truth).sum()),
    )
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def support(frame: pd.DataFrame) -> dict:
    return {
        "plays": len(frame), "games": int(frame.game_id.nunique()), "turnovers": int(frame.turnover.sum()),
        "defensive_actions": {
            **{action: int(frame.defensive_action.eq(action).sum()) for action in ACTIONS},
            "unknown": int(frame.defensive_action.isna().sum()),
        },
        "pff_family": int(frame.bdb_family.notna().sum()),
        "ngs_family": int(frame.ngs_family.notna().sum()),
        "pff_prevent_known": int(frame.bdb_prevent.notna().sum()),
        "pff_prevent_positive": int(frame.bdb_prevent.sum()),
        "ngs_prevent_positive": int(frame.defense_coverage_type.eq("PREVENT").sum()),
        "ngs_coverage_charted": int(frame.defense_coverage_type.notna().sum()),
        "bdb_any_rush_flags": int(frame.bdb_rush_flags.gt(0).sum()),
        "bdb_exact_rusher_count": int(frame.bdb_initial_rushers.notna().sum()),
        "bdb_extra_rushers_positive": int(frame.bdb_extra_rushers.sum()),
        "heavy_box_known": int(frame.heavy_box.notna().sum()),
        "heavy_box_positive": int(frame.heavy_box.sum()),
        "heavy_box_and_extra_rushers": int((frame.heavy_box & frame.bdb_extra_rushers).sum()),
        "aggressive_known": int(frame.aggressive.notna().sum()),
        "aggressive_positive": int(frame.aggressive.sum()),
        "prevent_and_extra_rushers": int((frame.bdb_prevent & frame.bdb_extra_rushers).sum()),
        "prevent_and_heavy_box": int((frame.bdb_prevent & frame.heavy_box).sum()),
        "ftn_raw_run_blitz_zero": int((frame.stratum.eq("run") & frame.n_blitzers.eq(0)).sum()),
    }


def compare(frame: pd.DataFrame, majority: str) -> dict:
    coverage = frame.dropna(subset=["bdb_family", "ngs_family"])
    man = coverage.bdb_family.eq("man")
    coverage_results = paired_accuracy(
        coverage.game_id, man, pd.Series(majority == "man", index=coverage.index),
        coverage.ngs_family.eq("man"), balanced=False,
    )
    prevent = frame.dropna(subset=["bdb_prevent", "bdb_initial_rushers", "ngs_box", "ngs_db"])
    low_rush = prevent.bdb_initial_rushers.le(3)
    narrow = low_rush & prevent.ngs_box.le(4) & prevent.ngs_db.ge(6)
    chart = prevent.bdb_prevent
    rush_pairs = frame.dropna(subset=["bdb_extra_rushers", "ftn_blitz"])
    extra = rush_pairs.bdb_extra_rushers
    blitz = rush_pairs.ftn_blitz
    chart_overlap = frame.dropna(subset=["bdb_prevent", "defense_coverage_type"])
    rush_agreement = {}
    for left, right in combinations(("bdb_initial_rushers", "ngs_rushers", "ftn_rushers"), 2):
        matched = frame.dropna(subset=[left, right])
        rush_agreement[f"{left}_vs_{right}"] = {
            "n": len(matched), "games": int(matched.game_id.nunique()),
            "agree": int(matched[left].eq(matched[right]).sum()),
        }
    return {
        "coverage": {
            **coverage_results,
            "bdb_vs_ngs": binary_counts(man, coverage.ngs_family.eq("man")),
        },
        "prevent": {
            **paired_accuracy(prevent.game_id, chart, low_rush, narrow, balanced=True),
            "baseline_counts": binary_counts(chart, low_rush),
            "feature_counts": binary_counts(chart, narrow),
            "positive_games": int(prevent.loc[chart, "game_id"].nunique()),
            "excluded_positives": int(frame.bdb_prevent.sum() - chart.sum()),
            "pff_vs_ngs_chart": binary_counts(
                chart_overlap.bdb_prevent, chart_overlap.defense_coverage_type.eq("PREVENT"),
            ),
        },
        "extra_rushers_vs_ftn_blitz": {
            "n": len(rush_pairs), "games": int(rush_pairs.game_id.nunique()),
            "both_positive": int((extra & blitz).sum()),
            "bdb_extra_only": int((extra & ~blitz).sum()),
            "ftn_blitz_only": int((~extra & blitz).sum()),
            "both_negative": int((~extra & ~blitz).sum()),
            "rush_count_agreement": rush_agreement,
        },
    }


def summarize(frame: pd.DataFrame) -> dict:
    development = frame.loc[frame.week.le(6)]
    holdout = frame.loc[frame.week.ge(7)]
    dev_family = development.bdb_family.value_counts()
    majority = "man" if dev_family.get("man", 0) > dev_family.get("zone", 0) else "zone"
    return {
        "development": {
            "weeks": [1, 2, 3, 4, 5, 6], **support(development),
            "bdb_majority_family": majority, "bdb_family_counts": dev_family.to_dict(),
            "by_stratum": {name: support(development.loc[development.stratum.eq(name)]) for name in STRATA},
        },
        "holdout": {
            "weeks": [7, 8, 9], **support(holdout), **compare(holdout, majority),
            "by_stratum": {
                name: {**support(part), **compare(part, majority)}
                for name in STRATA if not (part := holdout.loc[holdout.stratum.eq(name)]).empty
            },
        },
        "bootstrap": {"unit": "game", "replicates": REPLICATES, "seed": SEED},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bdb-root", type=Path, required=True)
    parser.add_argument("--nflverse-root", type=Path, required=True)
    parser.add_argument("--ftn-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-labels", type=Path, help="Optional per-play evidence for local use only")
    args = parser.parse_args()
    paths = {
        name: (args.bdb_root if name.endswith(".csv") else args.nflverse_root) / name
        for name in SOURCES
    }
    paths["ftn_charting_2022.parquet"] = args.ftn_file
    evidence = read_evidence(paths)
    results = summarize(evidence)
    results["sources"] = {
        name: {"url": url, "attribution": attribution, "terms": terms, "sha256": digest(paths[name])}
        for name, (url, attribution, terms) in SOURCES.items()
    }
    write_json(args.output, results)
    if args.local_labels is not None:
        args.local_labels.parent.mkdir(parents=True, exist_ok=True)
        evidence.to_parquet(args.local_labels, index=False)


if __name__ == "__main__":
    main()
