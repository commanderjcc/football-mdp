"""Evaluate the fixed situational Prevent screen and thin-cell pooling from local inputs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from report_defensive_actions import REPLICATES, SEED, read_evidence
from report_tracking_rushers import WEEKS, read_tracking

from football_transition.core.plays import gain_bin
from football_transition.mdp_optimized.defensive_actions.bdb_ngs_chart_rules import BDB_KEY, PLAY_KEY
from football_transition.mdp_optimized.defensive_actions.bdb_tracking_rushers import (
    rush_counts,
    settle_with_tracking,
)
from football_transition.mdp_optimized.defensive_actions.prevent_pooling import PRIOR_STRENGTH, pool_prevent
from football_transition.mdp_optimized.defensive_actions.situational_prevent import (
    detect_prevent,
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
PART = ["defenders_in_box", "defense_personnel", "number_of_pass_rushers"]
ACTIONS = ("run", "screen", "short_pass", "deep_pass")
STRENGTHS = (25.0, PRIOR_STRENGTH, 100.0)
EXPLOSIVE_BIN = gain_bin(15)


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
    old = frame.bdb_initial_rushers.le(3) & frame.ngs_box.le(4) & frame.ngs_db.ge(6)
    paired = frame[["bdb_initial_rushers", "ngs_box", "ngs_db"]].notna().all(axis=1)
    predictions = {"old": old.where(paired), "portable": frame.portable, "tracking": frame.tracking}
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


def support(rows: pd.DataFrame) -> dict:
    return {
        "charted_plays": int(rows.bdb_prevent.sum()),
        "charted_games": int(rows.loc[rows.bdb_prevent, "game_id"].nunique()),
        "charted_endpoints": int((rows.bdb_prevent & rows.target.notna()).sum()),
        "detected_plays": int(rows.tracking.sum()),
        "detected_games": int(rows.loc[rows.tracking, "game_id"].nunique()),
        "detected_endpoints": int((rows.tracking & rows.target.notna()).sum()),
    }


def explosive_risk(probabilities: Mapping[str, float]) -> float:
    return sum(
        p for target, p in probabilities.items()
        if target.startswith("offense_td|")
        or (target.startswith("normal|") and target.split("|")[1] >= EXPLOSIVE_BIN)
    )


def one_step_response(values: dict[str, float], prior_values: dict[str, float]) -> dict:
    # Screen a two-defense decision with a one-step loss, without a rollout.
    result: dict = {"explosive_or_td": values, "best_offense": None, "best_defense": None}
    if len(values) == len(ACTIONS):
        best = max(values, key=values.__getitem__)
        prevent, zone = values[best], max(prior_values.values())
        result.update(best_offense=best, prevent_worst_case=prevent, prior_worst_case=zone)
        result["best_defense"] = (
            "tie" if np.isclose(prevent, zone) else "prevent" if prevent < zone else "balanced_zone_prior"
        )
    return result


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
    pools, sensitivity = {}, {}
    for field, field_rows in development.groupby("field", observed=True):
        pools[field] = {}
        risks = {strength: {} for strength in STRENGTHS}
        prior_risks = {}
        all_box_run_risk = None
        for action in ACTIONS:
            cell = field_rows.loc[field_rows.offense.eq(action)]
            charted = cell.loc[cell.bdb_prevent, "target"].value_counts().to_dict()
            donor = cell.defensive_action.eq("balanced_zone")
            if action == "run":
                all_box = cell.loc[donor, "target"].value_counts(normalize=True)
                if not all_box.empty:
                    all_box_run_risk = explosive_risk(all_box.to_dict())
                donor &= cell.ngs_box.le(5)
            balanced = cell.loc[donor, "target"].value_counts().to_dict()
            fit = pool_prevent(charted, balanced)
            pools[field][action] = (
                {"charted_plays": sum(charted.values()), "prior_plays": 0, "probabilities": None}
                if fit is None else {**asdict(fit), "assumption_only": fit.assumption_only}
            )
            if fit is None:
                continue
            prior_risks[action] = explosive_risk({
                target: count / fit.prior_plays for target, count in balanced.items()
            })
            for strength in STRENGTHS:
                estimate = pool_prevent(charted, balanced, strength=strength)
                assert estimate is not None  # Same donor as the default fit.
                risks[strength][action] = explosive_risk(estimate.probabilities)
        sensitivity[field] = {
            str(strength): one_step_response(values, prior_risks)
            for strength, values in risks.items()
        }
        if all_box_run_risk is not None and "run" in prior_risks:
            sensitivity[field]["all_box_run_prior"] = one_step_response(
                {**risks[PRIOR_STRENGTH], "run": all_box_run_risk}, prior_risks,
            )
    return {
        "support": {
            split: {action: support(rows.loc[rows.offense.eq(action)]) for action in (*ACTIONS, "unknown")}
            for split, rows in [("development", development), ("holdout", holdout)]
        },
        "pools": pools, "one_step_sensitivity": sensitivity,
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
        frame["portable"] = detect_prevent(frame)
        frame["tracking"] = detect_prevent(frame, use_tracking=True)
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
            context = pd.read_parquet(archived[2022], columns=[*KEY, *SITUATION])
            bdb = bdb.merge(context, on=KEY, validate="one_to_one").merge(
                alignment, on=PLAY_KEY, how="left", validate="one_to_one",
            )
            bdb["portable"] = detect_prevent(bdb)
            bdb["tracking"] = detect_prevent(bdb, use_tracking=True)
    holdout = bdb.loc[bdb.week.ge(7)]
    sidecar = args.offense_labels.with_suffix(".json")
    export = json.loads(sidecar.read_text())
    export.pop("checkout_sha", None)  # The label hash pins content without embedding this report's commit.
    paths = [*archived.values(), *participation.values(), *ftn.values(), *bdb_paths.values(),
             args.offense_labels, args.bdb_root / "players.csv",
             *(args.bdb_root / f"tracking_week_{w}.parquet" for w in WEEKS)]
    write_json(args.output, {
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


if __name__ == "__main__":
    main()
