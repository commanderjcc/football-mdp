"""Calibrate a tracking rusher count on 2022 BDB dropbacks and use it to settle runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from report_defensive_actions import (
    BDB_MIRROR,
    BDB_TERMS,
    SOURCES,
    STRATA,
    binary_counts,
    paired_accuracy,
    read_evidence,
)

from football_transition.explainable.tracking import digest, write_json
from football_transition.mdp_optimized.defensive_actions.bdb_ngs_chart_rules import (
    ACTIONS,
    BDB_KEY,
    PLAY_KEY,
)
from football_transition.mdp_optimized.defensive_actions.bdb_tracking_rushers import (
    EXTRA_RUSHERS,
    OFFENSIVE_LINE,
    WINDOW_FRAMES,
    defender_gaps,
    is_rusher,
    rush_counts,
    settle_with_tracking,
)

TRACKING_MIRROR = (
    "https://raw.githubusercontent.com/erikhall6373/big_data_bowl_2025/"
    "3bec32fb823073f4aa59feb2efa82a725e9e3e60/data/"
)
WEEKS = range(1, 10)
TRACKING_SOURCES = {
    "players.csv": (BDB_MIRROR + "players.csv", "NFL Big Data Bowl 2025", BDB_TERMS),
    **{
        f"tracking_week_{week}.parquet": (
            TRACKING_MIRROR + f"tracking_week_{week}.parquet", "NFL Big Data Bowl 2025 / NGS", BDB_TERMS,
        )
        for week in WEEKS
    },
}
LOS_GRID = (0.25, 0.5, 0.75, 1.0)
LINEMAN_GRID = (1.0, 1.25, 1.5, 1.75, 2.0)
DROPBACKS = ("throw", "sack", "scramble")
POSITION_GROUPS = {
    **dict.fromkeys(["DE", "DT", "NT"], "defensive_line"),
    **dict.fromkeys(["OLB", "ILB", "MLB", "LB"], "linebacker"),
    **dict.fromkeys(["CB", "FS", "SS", "DB"], "defensive_back"),
}


def read_tracking(bdb_root: Path, evidence: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-defender gaps with positions and BDB flags, plus play-action flags."""
    players = pd.read_csv(bdb_root / "players.csv", usecols=["nflId", "position"])
    linemen = set(players.loc[players.position.isin(OFFENSIVE_LINE), "nflId"])
    extra = pd.read_csv(
        bdb_root / "plays.csv", dtype={"gameId": str},
        usecols=[*BDB_KEY, "possessionTeam", "playAction"],
    ).rename(columns=BDB_KEY)
    plays = evidence[[*PLAY_KEY, "defensiveTeam"]].merge(extra, on=PLAY_KEY, validate="one_to_one")
    gaps = []
    for week in WEEKS:
        tracking = pd.read_parquet(bdb_root / f"tracking_week_{week}.parquet", columns=[
            *BDB_KEY, "nflId", "frameId", "frameType", "club", "playDirection", "x", "y",
        ]).rename(columns=BDB_KEY)
        tracking["old_game_id"] = tracking.old_game_id.astype(str)
        tracking = tracking.merge(plays[PLAY_KEY], on=PLAY_KEY)
        gaps.append(defender_gaps(tracking, plays, linemen))
    flags = pd.read_csv(
        bdb_root / "player_play.csv", dtype={"gameId": str},
        usecols=[*BDB_KEY, "nflId", "wasInitialPassRusher"],
    ).rename(columns=BDB_KEY)
    gaps = pd.concat(gaps, ignore_index=True).merge(flags, on=[*PLAY_KEY, "nflId"], how="left")
    gaps["position_group"] = gaps.nflId.map(players.set_index("nflId").position).map(POSITION_GROUPS)
    return gaps, plays[[*PLAY_KEY, "playAction"]]


def five_plus(frame: pd.DataFrame) -> dict:
    truth = frame.bdb_initial_rushers.ge(EXTRA_RUSHERS).astype(bool)
    pred = frame.tracking_rushers.ge(EXTRA_RUSHERS).astype(bool)
    return {
        "n": len(frame), "games": int(frame.game_id.nunique()),
        "accuracy": float(truth.eq(pred).mean()) if len(frame) else None,
        "exact_count_agreement": float(frame.bdb_initial_rushers.eq(frame.tracking_rushers).mean())
        if len(frame) else None,
        "mean_count_difference": float((frame.tracking_rushers - frame.bdb_initial_rushers).mean())
        if len(frame) else None,
        **binary_counts(truth, pred),
    }


def scored(evidence: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Dropbacks where both BDB's complete count and the tracking count are known."""
    frame = evidence.loc[evidence.stratum.isin(DROPBACKS)].merge(counts, on=PLAY_KEY, how="left")
    return frame.loc[frame.bdb_initial_rushers.notna() & frame.tracking_rushers.notna()]


def calibrate(evidence: pd.DataFrame, gaps: pd.DataFrame) -> tuple[list[dict], dict]:
    development = evidence.loc[evidence.week.le(6)]
    grid = []
    for los_yards in LOS_GRID:
        for lineman_yards in LINEMAN_GRID:
            result = five_plus(scored(development, rush_counts(gaps, los_yards, lineman_yards)))
            grid.append({"los_yards": los_yards, "lineman_yards": lineman_yards, **result})
    best = max(grid, key=lambda row: (
        row["accuracy"], row["exact_count_agreement"], -row["los_yards"], -row["lineman_yards"],
    ))
    return grid, best


def defender_agreement(frame: pd.DataFrame, gaps: pd.DataFrame, los: float, lineman: float) -> dict:
    defenders = gaps.merge(frame[PLAY_KEY], on=PLAY_KEY)
    truth = defenders.wasInitialPassRusher.eq(1)
    pred = is_rusher(defenders, los, lineman)
    return {"n": len(defenders), "agree": int(truth.eq(pred).sum()), **binary_counts(truth, pred)}


def holdout_check(
    evidence: pd.DataFrame, gaps: pd.DataFrame, counts: pd.DataFrame, play_action: pd.DataFrame,
    los: float, lineman: float,
) -> dict:
    development = scored(evidence.loc[evidence.week.le(6)], counts)
    majority = development.bdb_initial_rushers.ge(EXTRA_RUSHERS).mean() > 0.5
    holdout = scored(evidence.loc[evidence.week.ge(7)], counts).merge(play_action, on=PLAY_KEY)
    result = {"development_majority_five_plus": bool(majority)}
    for name, part in [("all", holdout), ("play_action", holdout.loc[holdout.playAction])]:
        truth = part.bdb_initial_rushers.ge(EXTRA_RUSHERS).astype(bool)
        result[name] = {
            **five_plus(part),
            **paired_accuracy(
                part.game_id, truth, pd.Series(majority, index=part.index),
                part.tracking_rushers.ge(EXTRA_RUSHERS).astype(bool), balanced=False,
            ),
            "defenders": defender_agreement(part, gaps, los, lineman),
        }
    return result


def transfer(evidence: pd.DataFrame, gaps: pd.DataFrame, counts: pd.DataFrame, los: float, lineman: float) -> dict:
    """Descriptive checks of how the dropback-calibrated rule behaves on runs."""
    known = counts.loc[counts.tracking_rushers.notna(), PLAY_KEY]
    defenders = gaps.merge(known, on=PLAY_KEY).merge(evidence[[*PLAY_KEY, "week", "stratum"]], on=PLAY_KEY)
    defenders["rusher"] = is_rusher(defenders, los, lineman)
    # The same line threshold without the lineman gap, to show what the gap adds on runs.
    defenders["los_only"] = defenders.los_gap.le(los)
    defenders["kind"] = defenders.stratum.map(lambda s: "run" if s == "run" else "dropback")
    rates = defenders.loc[defenders.week.le(6)].groupby(["kind", "position_group"]).agg(
        size=("rusher", "size"), mean=("rusher", "mean"), los_only=("los_only", "mean"),
    )
    plays = evidence[[*PLAY_KEY, "week", "stratum"]].merge(counts, on=PLAY_KEY, how="left")
    distribution = {}
    for split, part in [("development", plays.week.le(6)), ("holdout", plays.week.ge(7))]:
        for kind, rows in [("run", plays.stratum.eq("run")), ("dropback", plays.stratum.isin(DROPBACKS))]:
            values = plays.loc[part & rows, "tracking_rushers"]
            distribution[f"{split}_{kind}"] = {
                "plays": len(values), "unknown": int(values.isna().sum()),
                "counts": {str(k): int(v) for k, v in values.dropna().value_counts().sort_index().items()},
            }
    return {
        "development_rusher_rate_by_position": {
            f"{kind}_{group}": {
                "defenders": int(row["size"]), "rate": float(row["mean"]), "los_only_rate": float(row["los_only"]),
            }
            for (kind, group), row in rates.iterrows()
        },
        "count_distribution": distribution,
    }


def actions(frame: pd.DataFrame) -> dict:
    def tally(column: str, part: pd.DataFrame) -> dict:
        return {**{a: int(part[column].eq(a).sum()) for a in ACTIONS}, "unknown": int(part[column].isna().sum())}

    return {
        name: {
            "plays": len(part),
            "chart_only": tally("chart_defensive_action", part),
            "with_tracking": tally("defensive_action", part),
            "bdb_extra_rushers_known": int(part.bdb_extra_rushers.notna().sum()),
            "tracking_count_known": int(part.tracking_rushers.notna().sum()),
            "extra_rushers_from_tracking": int(
                (part.bdb_extra_rushers.isna() & part.tracking_extra_rushers.notna()).sum()
            ),
        }
        for name, part in [("all", frame), *((s, frame.loc[frame.stratum.eq(s)]) for s in STRATA)]
        if len(part)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bdb-root", type=Path, required=True, help="BDB CSVs and tracking Parquets")
    parser.add_argument("--nflverse-root", type=Path, required=True)
    parser.add_argument("--ftn-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-labels", type=Path, help="Optional per-play evidence for local use only")
    args = parser.parse_args()
    paths = {
        name: (args.bdb_root if name.endswith(".csv") else args.nflverse_root) / name for name in SOURCES
    }
    paths["ftn_charting_2022.parquet"] = args.ftn_file
    paths.update({name: args.bdb_root / name for name in TRACKING_SOURCES})
    evidence = read_evidence(paths)
    gaps, play_action = read_tracking(args.bdb_root, evidence)

    grid, best = calibrate(evidence, gaps)
    los, lineman = best["los_yards"], best["lineman_yards"]
    counts = rush_counts(gaps, los, lineman)
    check = holdout_check(evidence, gaps, counts, play_action, los, lineman)
    interval = check["all"]["gain_ci95"]
    applied = interval is not None and interval[0] > 0
    settled = settle_with_tracking(evidence, counts if applied else counts.iloc[:0])
    results = {
        "rule": {
            "window_frames": WINDOW_FRAMES, "offensive_line_positions": sorted(OFFENSIVE_LINE),
            "los_grid": list(LOS_GRID), "lineman_grid": list(LINEMAN_GRID),
            "selected": {"los_yards": los, "lineman_yards": lineman}, "extra_rushers": EXTRA_RUSHERS,
        },
        "calibration": {"weeks": [1, 2, 3, 4, 5, 6], "grid": grid},
        "holdout": {"weeks": [7, 8, 9], **check},
        "decision": {"applied_to_unknown_extra_rushers": applied},
        "transfer": transfer(evidence, gaps, counts, los, lineman),
        "actions": {
            "development": actions(settled.loc[settled.week.le(6)]),
            "holdout": actions(settled.loc[settled.week.ge(7)]),
        },
        "sources": {
            name: {"url": url, "attribution": attribution, "terms": terms, "sha256": digest(paths[name])}
            for name, (url, attribution, terms) in {**SOURCES, **TRACKING_SOURCES}.items()
        },
    }
    write_json(args.output, results)
    if args.local_labels is not None:
        args.local_labels.parent.mkdir(parents=True, exist_ok=True)
        settled.to_parquet(args.local_labels, index=False)


if __name__ == "__main__":
    main()
