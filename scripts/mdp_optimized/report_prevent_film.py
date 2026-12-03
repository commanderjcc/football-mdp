"""Evaluate the fixed Prevent grid and report the default's matchup support and pooling."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path

import pandas as pd
from report_defensive_actions import binary_counts, read_evidence
from report_prevent_detection import (
    ACTIONS,
    KEY,
    PASS_SUPPORT_WEIGHT,
    REPLICATES,
    SEASONS,
    SEED,
    SITUATION,
    WEEKS,
    bootstrap_detection,
    bootstrap_endpoint_losses,
    endpoint_losses,
    matchup_counts,
    read_alignment,
    read_season,
    read_tracking,
    select_strength,
)

from football_transition.mdp_optimized.defensive_actions.bdb_ngs_chart_rules import PLAY_KEY
from football_transition.mdp_optimized.defensive_actions.bdb_tracking_rushers import (
    rush_counts,
    settle_with_tracking,
)
from football_transition.mdp_optimized.defensive_actions.prevent_pooling import pool_prevent
from football_transition.mdp_optimized.defensive_actions.situational_prevent import (
    PREVENT_MAX_LEAD,
    PREVENT_SAFETY_DEPTH,
    PREVENT_WINDOW_SECONDS,
    detect_prevent,
    legacy_detect_prevent,
    legacy_screen_prevent,
    prevent_situation,
    screen_inputs,
    screen_prevent,
)
from football_transition.mdp_optimized.field_position.chronological_endpoints import (
    PBP_COLUMNS,
    ordinary_play_outcomes,
)
from football_transition.tracking import digest, write_json

DETECTORS = ("old", "portable", "tracking", "revised_portable", "revised")
MATCHUPS = (*ACTIONS, "unknown")
FILM_SEED = 20261203
FIELD_BANDS = ["1–25", "26–50", "51–75", "76–99"]
FILM_CONTEXT = ["week", "time", "posteam", "defteam", "posteam_score", "defteam_score", "down", "ydstogo", "desc"]
PREVENT_GRID = tuple(product((60, 90, 120), (15, 20), (None, 16)))


def season_frame(pbp_path: Path, part_path: Path, ftn_path: Path, tracking: pd.DataFrame) -> pd.DataFrame:
    frame = read_season(pbp_path, part_path, ftn_path if ftn_path.is_file() else None)
    pbp = pd.read_parquet(pbp_path, columns=sorted(set(PBP_COLUMNS) | set(FILM_CONTEXT) | {"air_yards"}))
    outcomes, _ = ordinary_play_outcomes(pbp)
    frame = frame.merge(pbp[[*KEY, *FILM_CONTEXT, "air_yards"]], on=KEY, validate="one_to_one")
    frame = frame.merge(outcomes[[*KEY, "target"]], on=KEY, how="left", validate="one_to_one")
    frame = frame.merge(tracking, on=PLAY_KEY, how="left", validate="one_to_one")
    if ftn_path.is_file():
        screen_flags = pd.read_parquet(
            ftn_path, columns=["nflverse_game_id", "nflverse_play_id", "is_screen_pass"],
        ).rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
        frame = frame.merge(screen_flags.dropna(subset=KEY), on=KEY, how="left", validate="one_to_one")
    else:
        frame["is_screen_pass"] = pd.NA
    return frame


def classify(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(
        old=legacy_detect_prevent(frame),
        portable=legacy_screen_prevent(frame),
        tracking=legacy_screen_prevent(frame, use_tracking=True),
        revised_portable=screen_prevent(frame),
        revised=detect_prevent(frame),
    )


def film_metrics(rows: pd.DataFrame) -> dict:
    judged = rows.loc[rows.film_prevent.notna()]
    metrics = {}
    for detector in (*DETECTORS, "bdb_prevent"):
        prediction = judged[detector]
        metrics[detector] = {
            "assessed": int(prediction.notna().sum()),
            **binary_counts(judged.film_prevent, prediction.fillna(False)),
        }
    return {"reviewed": len(rows), "judged": len(judged), "metrics": metrics}


def grid_report(archive: pd.DataFrame, film: pd.DataFrame, bdb: pd.DataFrame) -> dict:
    references = {
        "film": (film, film.film_prevent),
        "pff_2022_weeks_1_9": (bdb, bdb.bdb_prevent),
    }
    for year in (2021, 2022):
        rows = archive.loc[archive.season.eq(year)]
        coverage = rows.defense_coverage_type.astype("string")
        references[f"ngs_{year}"] = (rows, coverage.eq("PREVENT"))

    variants = []
    for window, depth, max_lead in PREVENT_GRID:
        options = {"window_seconds": window, "safety_depth": depth, "max_lead": max_lead}
        called = screen_prevent(archive, use_tracking=True, **options)
        calls = archive.assign(detected=called, detected_runs=called & archive.is_run)
        counts = calls.groupby("season")[["detected", "detected_runs"]].sum().to_dict("index")
        variants.append({
            **options,
            "metrics": {
                name: bootstrap_detection(rows, truth, screen_prevent(rows, use_tracking=True, **options))
                for name, (rows, truth) in references.items()
            },
            "seasons": {str(year): totals for year, totals in counts.items()},
        })

    for variant in variants:
        baseline = next(
            row for row in variants
            if row["window_seconds"] == 60 and row["max_lead"] == variant["max_lead"]
            and row["safety_depth"] == variant["safety_depth"]
        )
        precision = variant["metrics"]["ngs_2021"]["precision"]["point"]
        baseline_precision = baseline["metrics"]["ngs_2021"]["precision"]["point"]
        ratio = precision / baseline_precision if precision is not None and baseline_precision else None
        variant["ngs_2021_precision_ratio_to_60s"] = ratio
        film_precision = variant["metrics"]["film"]["precision"]["point"]
        variant["passes"] = film_precision is not None and film_precision >= 0.75 and ratio is not None and ratio >= 2/3

    # For a given window, retain the existing score and depth conditions where possible.
    passing = [variant for variant in variants if variant["passes"]]
    selected = min(
        passing,
        key=lambda row: (-row["window_seconds"], row["max_lead"] is not None, row["safety_depth"]),
        default=None,
    )
    return {
        "default": {
            "window_seconds": PREVENT_WINDOW_SECONDS,
            "safety_depth": PREVENT_SAFETY_DEPTH,
            "max_lead": PREVENT_MAX_LEAD,
        },
        "selected": {
            name: selected[name] for name in ("window_seconds", "safety_depth", "max_lead")
        } if selected is not None else None,
        "bootstrap": {"replicates": REPLICATES, "seed": SEED, "unit": "game"},
        "variants": variants,
    }


def offense_and_field(frame: pd.DataFrame) -> pd.DataFrame:
    # Outside BDB, actual target depth is an observed proxy for support counts only.
    short = frame.air_yards.lt(15)
    pass_proxy = pd.Series("deep_pass", index=frame.index).mask(short, "short_pass").where(frame.air_yards.notna())
    pass_proxy = pass_proxy.mask(frame.is_screen_pass.eq(True), "screen")
    tracked_offense = frame.offensive_action.replace({"long_pass": "deep_pass"})
    offense = tracked_offense.where(frame.stratum.notna(), pass_proxy)
    return frame.assign(
        offense=offense.mask(frame.is_run, "run").fillna("unknown"),
        field=pd.cut(frame.yardline_100, [0, 25, 50, 75, 99], labels=FIELD_BANDS),
        # Film supersedes the label for adjudicated plays while raw predictions remain available.
        prevent_observation=frame.film_prevent.fillna(frame.revised),
    )


def observations(rows: pd.DataFrame, column: str) -> dict:
    selected = rows.loc[rows[column].fillna(False)]
    return {
        "plays": len(selected), "games": int(selected.game_id.nunique()),
        "endpoints": int(selected.target.notna().sum()),
    }


def matchup_support(rows: pd.DataFrame) -> dict:
    return {
        action: {
            column: observations(rows.loc[rows.offense.eq(action)], column)
            for column in ("revised", "film_prevent", "prevent_observation")
        }
        for action in MATCHUPS
    }


def pooling(bdb: pd.DataFrame, archive: pd.DataFrame) -> dict:
    development = bdb.loc[bdb.week.le(6)]
    holdout = bdb.loc[bdb.week.ge(7)]
    selection = select_strength(development, prevent_column="prevent_observation")
    strength = selection["strength"]
    counts = matchup_counts(development, prevent_column="prevent_observation")
    scores = {}
    for reference in ("revised", "film_prevent", "bdb_prevent"):
        scores[reference] = {}
        for name, actions in [("passes", ACTIONS[1:]), ("runs", ("run",))]:
            test = holdout.loc[holdout[reference].fillna(False) & holdout.offense.isin(actions) & holdout.target.notna()]
            scores[reference][name] = {
                "eligible_plays": len(test),
                **bootstrap_endpoint_losses(endpoint_losses(test, counts, strength)),
            }

    # The descriptive refit adds confirmed runs outside the BDB cohort. Proxy-only
    # archive rows do not enter it, and this post-review fit is never held-out scored.
    external_runs = archive.loc[
        archive.film_prevent.fillna(False) & archive.is_run & archive.stratum.isna()
    ]
    refit = pd.concat([bdb, external_runs], ignore_index=True)
    fits = matchup_counts(refit, prevent_column="prevent_observation")
    film_runs = refit.loc[refit.film_prevent.fillna(False) & refit.is_run & refit.target.notna()]
    run_folds = [
        endpoint_losses(
            held_out, matchup_counts(refit.loc[refit.game_id.ne(game)], prevent_column="prevent_observation"),
            strength,
        )
        for game, held_out in film_runs.groupby("game_id")
    ]
    pools = {}
    for field in FIELD_BANDS:
        pools[field] = {}
        for action in ACTIONS:
            observed, donor = fits.get((field, action), ({}, {}))
            fit = pool_prevent(observed, donor, strength=strength)
            pools[field][action] = (
                {**asdict(fit), "assumption_only": fit.assumption_only} if fit is not None else {"probabilities": None}
            )
            pools[field][action]["prevent_endpoint_plays"] = sum(observed.values())
            pools[field][action].pop("charted_plays", None)
            pools[field][action]["film_endpoint_plays"] = int((
                refit.field.eq(field) & refit.offense.eq(action) & refit.target.notna()
                & refit.film_prevent.fillna(False)
            ).sum())
    return {
        "development_selection": selection,
        "uniform_support_weight": PASS_SUPPORT_WEIGHT,
        "holdout": scores,
        "refit_pools": pools,
        "refit_support": matchup_support(refit),
        "film_run_leave_one_game_out": {
            "eligible_plays": len(film_runs),
            **bootstrap_endpoint_losses(pd.concat(run_folds, ignore_index=True)),
        } if run_folds else None,
    }


def draw_blinded(archive: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    reviewed = pd.MultiIndex.from_frame(gold[KEY])
    available = archive.loc[~pd.MultiIndex.from_frame(archive[KEY]).isin(reviewed)]
    # Reproduce the archived round-2 strata around the previous 60-second cutoff.
    situation = prevent_situation(available, q2_seconds=60, q4_seconds=60, max_lead=None).fillna(False)
    extended = prevent_situation(available, q2_seconds=75, q4_seconds=75, max_lead=None).fillna(False)
    clock = available.half_seconds_remaining
    box, db, _ = screen_inputs(available)
    positive = available.revised.fillna(False)
    negative = available.revised.eq(False).fillna(False)
    candidates = [
        ("positive_run", positive & available.is_run & clock.lt(50), 6),
        ("positive_nonrun", positive & ~available.is_run & clock.lt(50), 6),
        ("in_window_negative", situation & negative & clock.lt(50) & (db.ge(5) | box.le(5)), 10),
        ("inside_edge", situation & clock.between(50, 60) & db.ge(5), 4),
        ("outside_edge", extended & ~situation & db.ge(5), 4),
    ]
    parts = []
    for i, (stratum, mask, count) in enumerate(candidates):
        pool = available.loc[mask].sort_values(KEY)
        if stratum.endswith("_edge"):
            # Represent both quarters near the boundary on each side of the cutoff.
            picked = pool.groupby("qtr", group_keys=False).sample(n=count // 2, random_state=FILM_SEED + i)
        else:
            picked = pool.sample(n=count, random_state=FILM_SEED + i)
        parts.append(picked.assign(review_stratum=stratum))
    return pd.concat(parts).sample(frac=1, random_state=FILM_SEED).reset_index(drop=True)


def write_film_sample(sample: pd.DataFrame, output: Path, key: Path) -> None:
    sample = sample.astype({"play_id": "Int64"})
    sample[[*KEY, "review_stratum", "revised", "is_run", "half_seconds_remaining"]].to_csv(key, index=False)
    out = sample.assign(
        offense=sample.posteam,
        defense=sample.defteam,
        score=sample.posteam_score.astype("Int64").astype("string") + "-"
        + sample.defteam_score.astype("Int64").astype("string"),
        down_distance=sample.down.astype("Int64").astype("string") + "&"
        + sample.ydstogo.astype("Int64").astype("string"),
        description=sample.desc.str.split().str.join(" ").str.slice(0, 160),
        quarter=sample.qtr.astype("Int64"),
    ).rename(columns={"time": "clock"})
    out[[*KEY, "quarter", "clock", "offense", "defense", "score", "down_distance", "description"]].to_csv(
        output, index=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("nflverse-root", "ftn-root", "bdb-root", "offense-labels", "gold", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--blinded", type=Path)
    parser.add_argument("--local-key", type=Path)
    args = parser.parse_args()
    if (args.blinded is None) != (args.local_key is None):
        parser.error("--blinded and --local-key must be supplied together")
    archived = {y: args.nflverse_root / f"play_by_play_{y}.parquet" for y in SEASONS}
    participation = {y: args.nflverse_root / f"pbp_participation_{y}.parquet" for y in SEASONS}
    ftn = {y: args.ftn_root / f"ftn_charting_{y}.parquet" for y in SEASONS}
    bdb_paths = {name: args.bdb_root / name for name in ("plays.csv", "player_play.csv")}
    bdb_paths.update({p.name: p for p in (archived[2022], participation[2022], ftn[2022])})
    defense = read_evidence(bdb_paths)
    alignment = read_alignment(args.bdb_root, defense)
    gaps, _ = read_tracking(args.bdb_root, defense)
    defense = settle_with_tracking(defense, rush_counts(gaps, los_yards=0.5, lineman_yards=1.5))
    del gaps
    tracking = defense[[
        *PLAY_KEY, "stratum", "bdb_prevent", "defensive_action", "bdb_initial_rushers", "ngs_box", "ngs_db",
    ]].merge(alignment, on=PLAY_KEY, how="left", validate="one_to_one")
    offense = pd.read_parquet(args.offense_labels, columns=[*KEY, "offensive_action"])
    gold = pd.read_csv(args.gold, dtype={"film_prevent": "Float64"})
    gold["film_prevent"] = gold.film_prevent.astype("boolean")
    archive = pd.concat([
        season_frame(archived[y], participation[y], ftn[y], tracking).assign(season=y) for y in SEASONS
    ], ignore_index=True)
    archive = classify(archive.merge(offense, on=KEY, how="left", validate="one_to_one"))
    archive = offense_and_field(archive.merge(gold, on=KEY, how="left", validate="one_to_one"))
    film = gold[KEY].merge(archive, on=KEY, how="left", validate="one_to_one", indicator=True)
    if not film._merge.eq("both").all():
        raise ValueError("A reviewed film play is missing from the clean archive")
    # The historical BDB cohort has its own clean-snap filter. Preserve it for paired comparisons.
    pbp_2022 = pd.read_parquet(archived[2022], columns=sorted(set(PBP_COLUMNS) | set(SITUATION) | {"air_yards"}))
    outcomes, _ = ordinary_play_outcomes(pbp_2022)
    bdb = defense.merge(alignment, on=PLAY_KEY, how="left", validate="one_to_one")
    for source in (pbp_2022[[*KEY, *SITUATION, "air_yards"]], outcomes[[*KEY, "target"]], offense, gold):
        bdb = bdb.merge(source, on=KEY, how="left", validate="one_to_one")
    bdb = offense_and_field(classify(bdb.assign(is_run=bdb.stratum.eq("run"), is_screen_pass=pd.NA)))
    holdout = bdb.loc[bdb.week.ge(7)]
    inputs = set(archived.values()) | set(participation.values()) | set(ftn.values()) | set(bdb_paths.values())
    inputs.update([args.gold, args.offense_labels, args.bdb_root / "players.csv"])
    inputs.update(args.bdb_root / f"tracking_week_{w}.parquet" for w in WEEKS)
    write_json(args.output, {
        "inputs_sha256": {p.name: digest(p) for p in sorted(inputs) if p.is_file()},
        "grid": grid_report(archive, film, bdb),
        "film": {
            "all": film_metrics(film),
            **{name: film_metrics(rows) for name, rows in film.groupby("sample")},
        },
        "pff_holdout": {name: bootstrap_detection(holdout, holdout.bdb_prevent, holdout[name]) for name in DETECTORS},
        "seasons": {
            str(year): {
                "eligible": len(rows), "tracking_plays": int(rows.on_line.notna().sum()),
                "assessed": int(rows.revised.notna().sum()),
                "support": matchup_support(rows),
            }
            for year, rows in archive.groupby("season")
        },
        "bdb_matchups": matchup_support(bdb),
        "pooling": pooling(bdb, archive),
    })
    if args.blinded is not None:
        write_film_sample(draw_blinded(archive, gold), args.blinded, args.local_key)


if __name__ == "__main__":
    main()
