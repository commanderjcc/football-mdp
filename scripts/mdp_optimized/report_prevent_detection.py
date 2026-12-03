"""Evaluate the fixed situational Prevent screen and thin-cell pooling from local inputs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from report_defensive_actions import REPLICATES, SEED, read_evidence
from report_tracking_rushers import WEEKS, read_tracking

from football_transition.core.plays import action_support
from football_transition.mdp_optimized.defensive_actions.bdb_ngs_chart_rules import BDB_KEY, PLAY_KEY
from football_transition.mdp_optimized.defensive_actions.bdb_tracking_rushers import (
    rush_counts,
    settle_with_tracking,
)
from football_transition.mdp_optimized.defensive_actions.prevent_pooling import PRIOR_STRENGTH, pool_prevent
from football_transition.mdp_optimized.defensive_actions.situational_prevent import (
    legacy_detect_prevent,
    legacy_screen_prevent,
    snap_alignment,
)
from football_transition.mdp_optimized.field_position.chronological_endpoints import (
    PBP_COLUMNS,
    ordinary_play_outcomes,
)
from football_transition.mdp_optimized.playcall_imputation.nflverse_ftn_boosted_trees import (
    EXCLUDED_FLAGS,
    clean_snaps,
)
from football_transition.tracking import digest, write_json

KEY = ["game_id", "play_id"]
SEASONS = range(2021, 2026)
SITUATION = ["qtr", "half_seconds_remaining", "score_differential", "yardline_100"]
PART = ["defenders_in_box", "defense_personnel", "number_of_pass_rushers", "defense_coverage_type"]
ACTIONS = ("run", "screen", "short_pass", "deep_pass")
STRENGTHS = (1.0, 5.0, 10.0, 25.0, PRIOR_STRENGTH, 100.0)
PASS_TARGETS = action_support("dropback")
RUN_TARGETS = action_support("run")
PASS_SUPPORT_WEIGHT = 0.01


def read_alignment(root: Path, defense: pd.DataFrame) -> pd.DataFrame:
    positions = pd.read_csv(root / "players.csv", usecols=["nflId", "position"]).set_index("nflId").position
    alignments = []
    for week in WEEKS:
        snaps = pd.read_parquet(
            root / f"tracking_week_{week}.parquet",
            columns=[*BDB_KEY, "nflId", "club", "playDirection", "x"],
            filters=[("frameType", "==", "SNAP")],
        ).rename(columns=BDB_KEY)
        snaps["old_game_id"] = snaps.old_game_id.astype(str)
        alignments.append(snap_alignment(snaps, defense.loc[defense.week.eq(week)], positions))
    return pd.concat(alignments, ignore_index=True)


def read_season(pbp_path: Path, part_path: Path, ftn_path: Path | None) -> pd.DataFrame:
    columns = [*KEY, "old_game_id", *SITUATION, "play_type", "qb_dropback", "qb_scramble", "sack"]
    pbp = pd.read_parquet(pbp_path, columns=columns + EXCLUDED_FLAGS)
    clean = pbp.loc[clean_snaps(pbp), columns].copy()
    clean["is_run"] = clean.play_type.eq("run") & ~clean[["qb_dropback", "qb_scramble", "sack"]].eq(1).any(axis=1)
    participation = pd.read_parquet(part_path, columns=[*PLAY_KEY, *PART])
    clean = clean.merge(participation.dropna(subset=PLAY_KEY), on=PLAY_KEY, how="left", validate="one_to_one")
    if ftn_path is None:
        clean["n_pass_rushers"] = pd.NA
    else:
        ftn_keys = {"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"}
        ftn = pd.read_parquet(ftn_path, columns=[*ftn_keys, "n_pass_rushers"]).rename(columns=ftn_keys)
        clean = clean.merge(ftn.dropna(subset=KEY), on=KEY, how="left", validate="one_to_one")
    return clean


def bootstrap_detection(frame: pd.DataFrame, truth: pd.Series, prediction: pd.Series) -> dict:
    """Abstentions miss positives in the full-cohort recall. Resample whole games."""
    rows = frame.loc[truth.notna(), ["game_id"]].assign(
        positive=truth, called=prediction.fillna(False), assessed=prediction.notna(),
    )
    if rows.empty:
        return {"plays": 0}
    rows["hit"] = rows.positive & rows.called
    counts = rows.groupby("game_id")[["hit", "called", "positive"]].sum().to_numpy(dtype=int)
    hits, calls, positives = counts.sum(axis=0).tolist()
    sampled = np.random.default_rng(SEED).integers(len(counts), size=(REPLICATES, len(counts)))
    totals = counts[sampled].sum(axis=1)
    result = {
        "plays": len(rows), "games": len(counts), "assessed": int(rows.assessed.sum()),
        "tp": hits, "fp": calls - hits, "fn": positives - hits,
        "positive_games": int((counts[:, 2] > 0).sum()),
    }
    for metric, point_denominator, column in [("precision", calls, 1), ("recall", positives, 2)]:
        draws = totals[totals[:, column] > 0]
        result[metric] = {
            "point": hits / point_denominator if point_denominator else None,
            "ci95": np.quantile(draws[:, 0] / draws[:, column], [0.025, 0.975]).tolist() if len(draws) else None,
            "defined_draws": len(draws),
        }
    return result


def detector_scores(frame: pd.DataFrame) -> dict:
    paired = frame.old.notna()
    predictions = {name: frame[name] for name in ("old", "portable", "tracking")}
    # Compare on the exact old complete-case cohort, as well as all reference plays.
    return {
        "pff_all": {name: bootstrap_detection(frame, frame.bdb_prevent, p) for name, p in predictions.items()},
        "pff_old_complete": {
            name: bootstrap_detection(frame.loc[paired], frame.loc[paired, "bdb_prevent"], p.loc[paired])
            for name, p in predictions.items()
        },
        "pff_runs": {
            name: bootstrap_detection(frame, frame.bdb_prevent.where(frame.stratum.eq("run")), p)
            for name, p in predictions.items()
        },
        # The separate NGS provider used PREVENT in 2022. FTN has no Prevent label.
        "ngs_throws": {
            name: bootstrap_detection(
                frame, frame.defense_coverage_type.eq("PREVENT").astype("boolean").where(
                    frame.stratum.eq("throw") & frame.defense_coverage_type.notna(),
                ), p,
            )
            for name, p in predictions.items()
        },
    }


def film_review(holdout: pd.DataFrame) -> pd.DataFrame:
    old, tracking = holdout.old.fillna(False), holdout.tracking.fillna(False)
    disagreements = holdout.loc[old.ne(tracking)].sort_values(["half_seconds_remaining", *KEY])
    # Include every flagged run and sample both directions of disagreement.
    runs = disagreements.loc[disagreements.stratum.eq("run")]
    non_runs = disagreements.loc[disagreements.stratum.ne("run")]
    half_end = non_runs.qtr.isin([2, 4]) & non_runs.half_seconds_remaining.le(30)
    non_runs = pd.concat([non_runs.loc[half_end], non_runs.loc[~half_end]])
    old_only = non_runs.loc[non_runs.old.fillna(False)].head(2)
    tracking_only = non_runs.loc[non_runs.tracking.fillna(False)]
    charted_negative = tracking_only.loc[tracking_only.bdb_prevent.eq(False)].head(3)
    remaining = max(0, 12 - len(runs) - len(old_only) - len(charted_negative))
    other = tracking_only.drop(index=charted_negative.index).head(remaining)
    short_list = pd.concat([runs, charted_negative, other, old_only])
    return short_list.assign(
        quarter=short_list.qtr.astype("Int64"),
        score=short_list.posteam_score.astype("Int64").astype("string") + "-"
        + short_list.defteam_score.astype("Int64").astype("string"),
    ).rename(columns={"bdb_prevent": "pff_prevent"})[
        [*KEY, "quarter", "clock", "score", "stratum", "old", "tracking", "pff_prevent"]
    ]


def support(rows: pd.DataFrame) -> dict:
    return {
        "charted_plays": int(rows.bdb_prevent.sum()),
        "charted_games": int(rows.loc[rows.bdb_prevent, "game_id"].nunique()),
        "charted_endpoints": int((rows.bdb_prevent & rows.target.notna()).sum()),
        "detected_plays": int(rows.tracking.sum()),
        "detected_games": int(rows.loc[rows.tracking, "game_id"].nunique()),
        "detected_endpoints": int((rows.tracking & rows.target.notna()).sum()),
    }


def matchup_counts(rows: pd.DataFrame, *, prevent_column: str = "bdb_prevent") -> dict:
    counts = {}
    for (field, action), cell in rows.groupby(["field", "offense"], observed=True):
        donor = cell.defensive_action.eq("balanced_zone") & ~cell[prevent_column].fillna(False)
        if action == "run":
            donor &= cell.ngs_box.le(5)
        counts[field, action] = (
            cell.loc[cell[prevent_column].fillna(False), "target"].value_counts().to_dict(),
            cell.loc[donor, "target"].value_counts().to_dict(),
        )
    return counts


def charted_pass_endpoints(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.loc[rows.bdb_prevent & rows.offense.isin(ACTIONS[1:]) & rows.target.notna()]


def supported_probability(probability: float, support_size: int) -> float:
    return (1 - PASS_SUPPORT_WEIGHT) * probability + PASS_SUPPORT_WEIGHT / support_size


def endpoint_losses(rows: pd.DataFrame, counts: dict, strength: float) -> pd.DataFrame:
    losses = []
    for row in rows.itertuples(index=False):
        charted, donor = counts.get((row.field, row.offense), ({}, {}))
        fit = pool_prevent(charted, donor, strength=strength)
        if fit is None:
            continue
        support = RUN_TARGETS if row.offense == "run" else PASS_TARGETS
        pooled_p = supported_probability(fit.probabilities.get(row.target, 0), len(support))
        donor_p = supported_probability(donor.get(row.target, 0) / fit.prior_plays, len(support))
        losses.append((row.game_id, -np.log(pooled_p), -np.log(donor_p)))
    return pd.DataFrame(losses, columns=["game_id", "pooled", "donor_only"])


def select_strength(development: pd.DataFrame, *, prevent_column: str = "bdb_prevent") -> dict:
    passes = development.loc[
        development[prevent_column].fillna(False) & development.offense.isin(ACTIONS[1:]) & development.target.notna()
    ]
    folds = [
        (rows, matchup_counts(development.loc[development.game_id.ne(game)], prevent_column=prevent_column))
        for game, rows in passes.groupby("game_id")
    ]
    scores = {}
    for strength in STRENGTHS:
        losses = [endpoint_losses(rows, counts, strength).pooled.to_numpy() for rows, counts in folds]
        n = sum(len(fold) for fold in losses)
        scores[strength] = float(np.concatenate(losses).mean()) if n else None
    best = min((s for s in STRENGTHS if scores[s] is not None),
               key=lambda s: (scores[s], -s), default=PRIOR_STRENGTH)
    return {"strength": best, "log_loss": scores, "scored_plays": n, "games": len(folds)}


def bootstrap_endpoint_losses(losses: pd.DataFrame) -> dict:
    losses = losses.assign(difference=losses.pooled - losses.donor_only, n=1)
    by_game = losses.groupby("game_id").sum()
    result = {"scored_plays": len(losses), "games": len(by_game)}
    metrics = ["pooled", "donor_only", "difference"]
    if by_game.empty:
        return {**result, **dict.fromkeys(metrics)}
    counts = by_game[[*metrics, "n"]].to_numpy()
    samples = np.random.default_rng(SEED).integers(len(counts), size=(REPLICATES, len(counts)))
    totals = counts[samples].sum(axis=1)
    point = losses[metrics].mean()
    cis = np.quantile(totals[:, :-1] / totals[:, -1:], [0.025, 0.975], axis=0)
    return {
        **result,
        **{metric: {"point": float(point[metric]), "ci95": cis[:, i].tolist()} for i, metric in enumerate(metrics)},
    }


def matchup_report(frame: pd.DataFrame, raw_path: Path, offense_path: Path) -> dict:
    outcomes, _ = ordinary_play_outcomes(pd.read_parquet(raw_path, columns=list(PBP_COLUMNS)))
    offense = pd.read_parquet(offense_path, columns=[*KEY, "offensive_action"])
    frame = frame.merge(offense, on=KEY, how="left", validate="one_to_one").merge(
        outcomes[[*KEY, "target"]], on=KEY, how="left", validate="one_to_one",
    )
    frame["offense"] = frame.offensive_action.replace({
        "interior_run": "run", "outside_run": "run", "long_pass": "deep_pass",
    }).mask(frame.stratum.eq("run"), "run").fillna("unknown")
    # Field bands are the only conditioning variable for this diagnostic apart from actions.
    frame["field"] = pd.cut(
        frame.yardline_100, [0, 25, 50, 75, 99], labels=["1–25", "26–50", "51–75", "76–99"],
    )
    development = frame.loc[frame.week.le(6)]
    holdout = frame.loc[frame.week.ge(7)]
    selection = select_strength(development)
    strength = selection["strength"]
    counts = matchup_counts(development)
    test_passes = charted_pass_endpoints(holdout)
    pools = {}
    for field in development.field.dropna().sort_values().unique():
        pools[field] = {}
        for action in ACTIONS:
            charted, donor = counts.get((field, action), ({}, {}))
            fit = pool_prevent(charted, donor, strength=strength)
            pools[field][action] = (
                {"charted_plays": sum(charted.values()), "prior_plays": 0, "probabilities": None}
                if fit is None else {**asdict(fit), "assumption_only": fit.assumption_only}
            )
    return {
        "support": {
            split: {action: support(rows.loc[rows.offense.eq(action)]) for action in (*ACTIONS, "unknown")}
            for split, rows in [("development", development), ("holdout", holdout)]
        },
        "pools": pools,
        "pass_endpoints": {
            "uniform_support_weight": PASS_SUPPORT_WEIGHT,
            "development_selection": selection,
            "holdout": {
                "eligible_plays": len(test_passes),
                **bootstrap_endpoint_losses(endpoint_losses(test_passes, counts, strength)),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bdb-root", type=Path, required=True)
    parser.add_argument("--nflverse-root", type=Path, required=True)
    parser.add_argument("--ftn-root", type=Path, required=True)
    parser.add_argument("--offense-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archived = {y: args.nflverse_root / f"play_by_play_{y}.parquet" for y in SEASONS}
    participation = {y: args.nflverse_root / f"pbp_participation_{y}.parquet" for y in SEASONS}
    ftn = {y: args.ftn_root / f"ftn_charting_{y}.parquet" for y in range(2022, 2026)}
    bdb_paths = {name: args.bdb_root / name for name in ("plays.csv", "player_play.csv")}
    bdb_paths.update({p.name: p for p in (archived[2022], participation[2022], ftn[2022])})
    bdb = read_evidence(bdb_paths)
    alignment = read_alignment(args.bdb_root, bdb)
    gaps, _ = read_tracking(args.bdb_root, bdb)
    bdb = settle_with_tracking(bdb, rush_counts(gaps, los_yards=0.5, lineman_yards=1.5))
    del gaps

    seasons = {}
    for year in SEASONS:
        frame = read_season(archived[year], participation[year], ftn.get(year))
        frame = frame.merge(alignment, on=PLAY_KEY, how="left", validate="one_to_one")
        frame["portable"] = legacy_screen_prevent(frame)
        frame["tracking"] = legacy_screen_prevent(frame, use_tracking=True)
        seasons[str(year)] = {
            "plays": len(frame), "games": int(frame.game_id.nunique()),
            "run_plays": int(frame.is_run.sum()),
            "box_known": int(frame.defenders_in_box.notna().sum()),
            "tracking_plays": int(frame.on_line.notna().sum()),
            "ftn_rushers_recorded": int(frame.n_pass_rushers.notna().sum()),
            **{
                tier: {
                    "assessed": int(frame[tier].notna().sum()), "detected": int(frame[tier].sum()),
                    "detected_runs": int((frame[tier] & frame.is_run).sum()),
                }
                for tier in ["portable", "tracking"]
            },
        }
        if year == 2022:
            # Keep the original clean BDB evaluation cohort even where a season filter differs.
            context = pd.read_parquet(
                archived[2022], columns=[*KEY, *SITUATION, "time", "posteam_score", "defteam_score"],
            ).rename(columns={"time": "clock"})
            bdb = bdb.merge(context, on=KEY, validate="one_to_one").merge(
                alignment, on=PLAY_KEY, how="left", validate="one_to_one",
            )
            bdb["old"] = legacy_detect_prevent(bdb)
            bdb["portable"] = legacy_screen_prevent(bdb)
            bdb["tracking"] = legacy_screen_prevent(bdb, use_tracking=True)
    holdout = bdb.loc[bdb.week.ge(7)]
    sidecar = args.offense_labels.with_suffix(".json")
    export = json.loads(sidecar.read_text())
    export.pop("checkout_sha", None)  # The label hash pins content without embedding this report's commit.
    paths = [*archived.values(), *participation.values(), *ftn.values(), *bdb_paths.values(),
             args.offense_labels, args.bdb_root / "players.csv",
             *(args.bdb_root / f"tracking_week_{w}.parquet" for w in WEEKS)]
    write_json(args.output, {
        "default_labeler": "old",
        "inputs_sha256": {p.name: digest(p) for p in paths},
        "offense_export": export,
        "bootstrap": {"replicates": REPLICATES, "seed": SEED, "unit": "game"},
        "holdout": {
            "plays": len(holdout), "games": int(holdout.game_id.nunique()), "weeks": [7, 8, 9],
            "tracking_plays": int(holdout.on_line.notna().sum()),
            **detector_scores(holdout),
        },
        "seasons": seasons,
        "matchups": matchup_report(bdb, archived[2022], args.offense_labels),
    })
    film_review(holdout).to_csv(args.output.with_name("film-review.csv"), index=False)


if __name__ == "__main__":
    main()
