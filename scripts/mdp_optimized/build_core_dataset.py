"""Build the frozen scrimmage dataset and aggregate reports from local snapshots."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

# Cap BLAS/OpenMP before importing numerical libraries. The models use small systems.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from audit_latent_pass_depth import (
    bdb_evidence,
    encode_evidence,
    fit_and_predict,
    load_dropbacks,
    prior_features,
)
from export_bdb_playcall_labels import export_offense
from report_defensive_actions import SOURCES, read_evidence
from report_playcall_imputation import NEW_PROVIDER_SEASONS
from report_prevent_detection import read_alignment
from report_team_strength_strategies import pregame_features
from report_tracking_rushers import calibrate, holdout_check, read_tracking

from football_transition.core.dataset import (
    DEFENSE,
    DEFENSE_WEIGHTS,
    KEY,
    OFFENSE,
    OFFENSE_WEIGHTS,
    transition_rows,
    validate_weights,
)
from football_transition.mdp_optimized.defensive_actions.bdb_tracking_rushers import (
    rush_counts,
    settle_with_tracking,
)
from football_transition.mdp_optimized.defensive_actions.situational_prevent import detect_prevent
from football_transition.mdp_optimized.offensive_actions.nonthrow_pass_depth import (
    fit_scramble_run_duration,
    label_nonthrows,
)
from football_transition.mdp_optimized.offensive_actions.pass_depth import anchor_throws
from football_transition.mdp_optimized.playcall_imputation import nflverse_ftn_boosted_trees as imputer
from football_transition.mdp_optimized.stadium.nflverse_schedule import STADIUM_FEATURES, add_stadium_features
from football_transition.mdp_optimized.team_strength import game_dominance, rare_event_rates
from football_transition.mdp_optimized.team_strength.epa_ridge import prepare_epa_plays
from football_transition.mdp_optimized.team_strength.market_implied import implied_points
from football_transition.mdp_optimized.weather.field_relative_wind_study import SNAP, snap_features
from football_transition.mdp_optimized.weather.nflverse_game_weather_study import WEATHER, attach_weather

YEARS = range(2021, 2026)
ROOT = Path(__file__).resolve().parents[2]
TIER_COLUMNS = [column for columns in imputer.TIERS["design_ftn"] for column in columns]
FTN_KEY = {"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"}
CANDIDATES = [
    "field_band", "yards_offense", "yards_defense", "epa_offense", "epa_defense",
    "success_offense", "success_defense", "dominance_for", "dominance_against", "dominance_home_advantage",
    "implied_for", "implied_against", "sack_offense", "sack_defense", "turnover_offense", "turnover_defense",
    "explosive_offense", "explosive_defense", *STADIUM_FEATURES, "weather_exposure", *WEATHER,
    *SNAP, "wind_resolution", "precip_resolution",
]


def attach(frame: pd.DataFrame, fields: pd.DataFrame, key: list[str] = KEY) -> pd.DataFrame:
    return frame.merge(fields, on=key, how="left", validate="many_to_one")


def bdb_defense(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the current chart and tracking rules before applying the separate Prevent label."""
    paths = {
        name: (args.bdb_root if name.endswith(".csv") else args.pbp_root) / name for name in SOURCES
    }
    paths["ftn_charting_2022.parquet"] = args.ftn_root / "ftn_charting_2022.parquet"
    evidence = read_evidence(paths)
    gaps, play_action = read_tracking(args.bdb_root, evidence)
    _, best = calibrate(evidence, gaps)
    los, lineman = best["los_yards"], best["lineman_yards"]
    counts = rush_counts(gaps, los, lineman)
    check = holdout_check(evidence, gaps, counts, play_action, los, lineman)
    interval = check["all"]["gain_ci95"]
    settled = settle_with_tracking(evidence, counts if interval is not None and interval[0] > 0 else counts.iloc[:0])
    alignment = read_alignment(args.bdb_root, evidence)
    return settled[KEY + ["defensive_action", "bdb_initial_rushers"]], alignment


def pass_depth(args: argparse.Namespace, timing: pd.DataFrame) -> pd.DataFrame:
    """Fit #64 on training seasons, then apply #66 to every timed nonthrow."""
    rows = load_dropbacks(args.pbp_root, args.ftn_root)
    tracking = bdb_evidence(rows, args.bdb_root, args.bdb_root / "players.csv")
    rows = attach(attach(rows, tracking), timing)
    rpo = rows.is_rpo.eq(True) | rows.pff_runPassOption.eq(1)
    screen = rows.is_screen_pass.eq(True)
    eligible = ~rpo & ~screen
    candidates = rows.loc[eligible].reset_index(drop=True)
    throws = candidates.outcome.eq("throw").to_numpy()
    anchor = anchor_throws(candidates, "code_1").to_numpy()
    anchors = np.where(anchor, candidates.air_yards.ge(15).astype(float), np.nan)
    features = prior_features(candidates, 15)
    release, trajectory = encode_evidence(candidates)
    evidence = (release, replace(trajectory, code=np.where(throws, trajectory.code, -1)))
    train = throws & candidates.season.le(2023).to_numpy()
    _, posterior, _ = fit_and_predict(features, evidence, anchors, train)
    rows["latent_deep"] = np.nan
    rows.loc[eligible, "latent_deep"] = posterior
    rows["depth_source"] = pd.Series(
        np.select([anchor, (release.code >= 0) | (trajectory.code >= 0)],
                  ["primary_air_yards", "latent_throw_evidence"], default="presnap_prior"),
        index=rows.index[eligible],
    )
    # Excluded known RPO and screen rows keep their fixed call and have no depth prior.
    prior_input = rows.assign(outcome=rows.outcome.where(eligible, "other"))
    all_features = prior_features(prior_input, 15)
    all_features.loc[eligible, "earlier_deep"] = features.earlier_deep.to_numpy()
    rows["p_deep"] = rows.latent_deep
    # label_nonthrows keeps these known calls fixed (RPO as run, charted screen as screen).
    rows["offensive_action"] = pd.Series(np.select([rpo, screen], ["run", "screen"], default=""), index=rows.index)
    rows["offensive_action"] = rows.offensive_action.replace("", pd.NA)
    duration = fit_scramble_run_duration(rows.loc[eligible & rows.season.le(2023)])
    nonthrows = label_nonthrows(rows, duration)
    rows.loc[nonthrows.index, "latent_deep"] = rows.p_deep.loc[nonthrows.index]
    open_nonthrows = nonthrows.index[eligible.loc[nonthrows.index]]
    rows.loc[open_nonthrows, "depth_source"] = "presnap_prior"
    timed = nonthrows.loc[nonthrows.nonthrow_seconds.notna() & eligible.loc[nonthrows.index]]
    rows.loc[timed.index, "latent_deep"] = timed.nonthrow_label.eq("deep_pass").astype(float)
    rows.loc[timed.index, "depth_source"] = "nonthrow_" + timed.timing_source
    rows["label_ctx_pass_depth_eligible"] = eligible
    rows["label_ctx_known_dropback_rpo"] = rpo
    rows["label_ctx_prior_earlier_deep"] = all_features.earlier_deep
    rows["label_ctx_screen_rpo_charted"] = (
        (rows.is_screen_pass.notna() & rows.is_rpo.notna()) | rpo | screen
    )
    rows = rows.join(nonthrows.rename(columns={
        "nonthrow_seconds": "label_ctx_nonthrow_seconds", "timing_source": "label_ctx_nonthrow_source",
        "nonthrow_label": "label_ctx_nonthrow_label",
    }))
    return rows[KEY + ["latent_deep", "depth_source", *[c for c in rows if c.startswith("label_ctx_")]]]


def tier_masks(fields: pd.DataFrame, label: str) -> dict[str, pd.Series]:
    """Select the imputer tier per snap as the playcall imputation report applies them.

    Only FTN-charted snaps use an FTN tier. Defense drops NGS coverage for the post-provider-change
    seasons and wherever the participation coverage is missing. Offense keeps the report's two tiers.
    """
    charted = fields.ftn_charted.fillna(False).astype(bool)
    if label != "defensive_action":
        return {"design": ~charted, "design_ftn": charted}
    blind = charted & (fields.season.isin(NEW_PROVIDER_SEASONS) | fields.coverage_type.isna())
    return {"design": ~charted, "design_ftn": charted & ~blind, imputer.COVERAGE_BLIND_TIER: blind}


def impute_calls(fields: pd.DataFrame, chart: pd.DataFrame, label: str, classes: tuple[str, ...]) -> np.ndarray:
    """Use the two report design tiers, trained on charted BDB development weeks."""
    training = attach(fields.drop(columns=[label], errors="ignore"), chart[KEY + [label]])
    training = training.loc[training.season.eq(2022) & training.week.le(6) & training[label].isin(classes)]
    if set(training[label]) != set(classes):
        raise ValueError(f"Missing BDB development classes for {label}")
    predictions = np.zeros((len(fields), len(classes)))
    for tier, use in tier_masks(fields, label).items():
        if not use.any():
            continue
        categories = imputer.vocabulary(training, tier)
        x = imputer.encode(training, tier, categories)
        model = imputer.fit_imputer(x, training[label], iterations=100)
        predictions[use] = imputer.probabilities(model, imputer.encode(fields.loc[use], tier, categories), classes)
    return predictions


def offense_weights(rows: pd.DataFrame, chart: pd.DataFrame) -> pd.DataFrame:
    classes = ("screen", "short_pass", "long_pass")
    # BDB labels only train the imputer for missing screens and dropback RPO depth.
    predictions = impute_calls(rows, chart, "offensive_action", classes)
    designed = rows.action.eq("run").to_numpy()
    # Known dropback RPOs are grouped with runs, as in the BDB offense labels.
    rpo = rows.get("label_ctx_known_dropback_rpo", pd.Series(False, index=rows.index)).fillna(False).to_numpy(bool)
    run = designed | rpo
    ftn_screen = rows.ftn_screen.to_numpy(dtype=float)
    screen = np.where(np.isfinite(ftn_screen), ftn_screen, predictions[:, 0])
    nonthrow = (rows.is_sack | rows.is_scramble).to_numpy(bool)
    nonthrow_call = rows.get("label_ctx_nonthrow_label", pd.Series(pd.NA, index=rows.index))
    charted_screen = nonthrow & ((ftn_screen == 1) | nonthrow_call.eq("screen").fillna(False).to_numpy(bool))
    # Other sacks/scrambles use only the configured nonthrow depth rule/prior. Screen-flagged ones stay screens.
    screen = np.where(run, 0, np.where(charted_screen, 1, np.where(nonthrow, 0, screen)))
    imputed_deep = predictions[:, 2] / predictions[:, 1:].sum(axis=1)
    deep = rows.latent_deep.fillna(pd.Series(imputed_deep, index=rows.index)).to_numpy()
    weights = np.column_stack((run, screen, (1 - run - screen) * (1 - deep), (1 - run - screen) * deep))
    source = rows.depth_source.fillna("imputed_depth").astype(str)
    source = source.mask(~run & ~nonthrow & rows.ftn_screen.isna(), "imputed_screen+" + source)
    source = source.mask(screen == 1, "ftn_screen").mask(designed, "designed_run").mask(rpo & ~designed, "known_rpo")
    return pd.DataFrame(weights, columns=OFFENSE_WEIGHTS).assign(offense_label_source=source)


def defense_weights(rows: pd.DataFrame, chart: pd.DataFrame) -> pd.DataFrame:
    # Train only the three non-Prevent classes. The situational detector supplies all Prevent mass.
    classes = DEFENSE[1:]
    probabilities = impute_calls(rows, chart, "defensive_action", classes)
    known = rows.defensive_action.isin(classes)
    for index, name in enumerate(classes):
        probabilities[known, index] = rows.loc[known, "defensive_action"].eq(name)
    prevent = detect_prevent(rows)
    called = prevent.fillna(False).to_numpy(dtype=bool)
    probabilities[called] = 0
    source = np.select([called & rows.on_line.notna(), called, known], [
        "situational_tracking", "situational_portable", "bdb_chart_or_tracking",
    ], default="imputed_nonprevent")
    return pd.DataFrame(
        np.column_stack([called, probabilities]), columns=DEFENSE_WEIGHTS,
    ).assign(defense_label_source=source, label_ctx_prevent_call=prevent)


def season_inputs(args: argparse.Namespace):
    transitions, contexts, strength, dominance, market, weather, timing = [], [], [], [], [], [], []
    for year in YEARS:
        raw = pd.read_parquet(args.pbp_root / f"play_by_play_{year}.parquet")
        if not raw.season.eq(year).all():
            raise ValueError(f"Unexpected play-by-play season in {year} input")
        part = pd.read_parquet(args.pbp_root / f"pbp_participation_{year}.parquet")
        ftn_path = args.ftn_root / f"ftn_charting_{year}.parquet"
        ftn = pd.read_parquet(ftn_path) if 2022 <= year <= 2024 else None
        rows = transition_rows(raw)
        transitions.append(rows)
        normalized = raw.assign(qb_dropback=raw.qb_dropback.mask(raw[["qb_scramble", "sack"]].eq(1).any(axis=1), 1))
        fields = imputer.every_season_fields(normalized, part, ftn)
        rush = ftn.rename(columns=FTN_KEY)[KEY + ["n_pass_rushers"]] if ftn is not None else None
        fields = attach(fields, rush) if rush is not None else fields.assign(n_pass_rushers=np.nan)
        contexts.append(fields)
        strength.append(rare_event_rates.rare_event_flags(prepare_epa_plays(raw)))
        dominance.append(game_dominance.game_dominance(raw))
        market.append(implied_points(raw))
        weather.append(raw.loc[raw.play_type.isin(["run", "pass"]), KEY + [
            "roof", "temp", "wind", "weather", "stadium_id", "game_date", "season", "time_of_day",
            "posteam", "defteam", "qtr",
        ]])
        timing.append(attach(
            rows[KEY + ["live_seconds"]],
            raw[KEY + ["rushing_yards", "fumble", "lateral_rush"]],
        ))
    return tuple(pd.concat(frames, ignore_index=True) for frames in (
        transitions, contexts, strength, dominance, market, weather, timing,
    ))


def candidate_features(args: argparse.Namespace, rows, history, dominance, market, weather):
    matchup = rows[KEY + ["action", "date", "possession", "defense_team"]].rename(columns={
        "date": "game_date", "possession": "posteam", "defense_team": "defteam",
    })
    matchup["game_date"] = matchup.game_date.dt.strftime("%Y-%m-%d")
    # The study's adapter accepts one representative row per date/team/family.
    keys = ["game_date", "action", "posteam", "defteam"]
    representatives = matchup.drop_duplicates(keys)
    snapshot = pregame_features(history, representatives)
    values = [column for column in snapshot if column in CANDIDATES]
    matchup = attach(matchup, snapshot[keys + values], keys)
    teams = ["game_id", "posteam"]
    matchup = attach(matchup, market.rename(columns={"team": "posteam"}), teams)
    ratings = game_dominance.pregame_team_dominance(dominance)
    matchup = attach(matchup, ratings.rename(columns={"team": "posteam"}), teams)
    if args.schedules:
        schedule = pd.read_csv(args.schedules, low_memory=False)
        matchup = add_stadium_features(matchup, schedule)
        matchup[list(STADIUM_FEATURES)] = matchup[list(STADIUM_FEATURES)].replace("unknown", None)
    venues = pd.read_csv(ROOT / "reports/weather/venues.csv")
    observations, _ = attach_weather(weather, venues)
    if args.weather_cache:
        goals = pd.read_csv(args.weather_cache / "gamebook_goals.csv")
        observations, _ = snap_features(observations, venues, goals, args.weather_cache / "iem", fetch=False)
    observations = observations.rename(columns={"exposure": "weather_exposure"})
    weather_columns = [c for c in observations if c in CANDIDATES and c not in matchup]
    return attach(matchup[KEY + [c for c in matchup if c in CANDIDATES]], observations[KEY + weather_columns])


def build(args: argparse.Namespace) -> pd.DataFrame:
    rows, fields, history, dominance, market, weather, timing = season_inputs(args)
    chart, alignment = bdb_defense(args)
    offense = export_offense(ROOT, args.bdb_root, player_crosswalk=args.player_crosswalk)
    latent = pass_depth(args, timing)
    inputs = attach(rows[KEY + ["action", "is_sack", "is_scramble"]], fields)
    # Use the state from the cohort for rows outside the old imputation study's filter.
    fixed = rows[KEY + ["season", "week", "quarter", "half_seconds_remaining", "score_differential", "yardline_100"]]
    inputs = attach(inputs.drop(columns=["season", "week", "qtr", "score_differential", "yardline_100",
                                         "half_seconds_remaining"]), fixed).rename(columns={"quarter": "qtr"})
    inputs = attach(attach(inputs, latent), chart)
    pbp = pd.read_parquet(args.pbp_root / "play_by_play_2022.parquet", columns=["old_game_id", *KEY])
    aligned = attach(alignment, pbp, ["old_game_id", "play_id"])
    inputs = attach(inputs, aligned[KEY + ["on_line", "deep_safeties", "deep_safeties_20"]])
    offense_calls = offense_weights(inputs, offense.replace({"offensive_action": {"deep_pass": "long_pass"}}))
    defense_calls = defense_weights(inputs, chart)
    label_columns = [c for c in inputs if c.startswith("label_ctx_")]
    context_columns = [c for c in TIER_COLUMNS if c not in {"qtr", "half_seconds_remaining", "score_differential"}]
    context = inputs[context_columns + ["on_line", "deep_safeties", "bdb_initial_rushers"]].add_prefix("label_ctx_")
    rows = rows.join([offense_calls, defense_calls, inputs[label_columns], context])
    rows = attach(rows, candidate_features(args, rows, history, dominance, market, weather))
    validate_weights(rows)
    return rows


def markdown_table(headings: list[str], records) -> str:
    def row(values) -> str:
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([row(headings), row(["---"] * len(headings)), *map(row, records)])


def summary(rows: pd.DataFrame) -> str:
    sections = ["# Core scrimmage dataset", "Generated from the local source snapshots by the dataset CLI."]
    seasons = [(season, group) for season, group in rows.groupby("season")]
    sections += ["## Cohort", markdown_table(
        ["Season", "Split", "Games", "Snaps", "Known event and endpoint", "Live time known"],
        ((year, group.split.iloc[0], group.game_id.nunique(), len(group),
          group.endpoint_status.eq("known").sum(), group.live_seconds.count()) for year, group in seasons),
    )]
    for column in ["offense_label_source", "defense_label_source", "label_ctx_nonthrow_source", "outcome",
                   "next_state_status"]:
        counts = pd.crosstab(rows[column].astype("string").fillna("missing"), rows.season)
        sections += [f"## {column}", markdown_table([column, *counts.columns], counts.itertuples())]
    sections += ["## Weight validation", markdown_table(
        ["Season", "Maximum offense sum error", "Maximum defense sum error", "Joint mass"],
        ((year, f"{(group[OFFENSE_WEIGHTS].sum(axis=1) - 1).abs().max():.3g}",
          f"{(group[DEFENSE_WEIGHTS].sum(axis=1) - 1).abs().max():.3g}",
          f"{(group[OFFENSE_WEIGHTS].sum(axis=1) * group[DEFENSE_WEIGHTS].sum(axis=1)).sum():.3f}")
         for year, group in seasons),
    ), "All weights are finite and lie in [0, 1]."]
    support = []
    for offense, off_weight in zip(OFFENSE, OFFENSE_WEIGHTS, strict=True):
        for defense, def_weight in zip(DEFENSE, DEFENSE_WEIGHTS, strict=True):
            record = [offense, defense]
            for _, group in seasons:
                weight = group[off_weight] * group[def_weight]
                record.append(f"{weight.sum():.1f} / {weight.gt(0).sum()}")
            support.append(record)
    sections += ["## Offense × defense support",
                 "Each cell reports weighted snap mass / snaps with positive mass.",
                 markdown_table(["Offense", "Defense", *[year for year, _ in seasons]], support)]
    sections += ["## Candidate feature missingness", markdown_table(
        ["Column", *[year for year, _ in seasons]],
        ((column, *(f"{group[column].isna().mean():.1%}" for _, group in seasons)) for column in CANDIDATES),
    )]
    return "\n\n".join(sections) + "\n"


def stabilize_columns(rows: pd.DataFrame) -> pd.DataFrame:
    # Optional caches can be absent without changing the parquet schema.
    text_candidates = {"weather_exposure", *STADIUM_FEATURES, "wind_resolution", "precip_resolution"}
    for column in CANDIDATES:
        if column not in rows:
            rows[column] = np.nan
        if column != "field_band":
            rows[column] = rows[column].astype("string" if column in text_candidates else "float64")
    integer_columns = [
        "play_id", "season", "week", "down", "quarter", "field_band", "posteam_score", "defteam_score",
        "yardline_100", "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining",
        "next_down", "next_quarter", "next_posteam_score", "next_defteam_score", "next_score_differential",
        "next_posteam_timeouts_remaining", "next_defteam_timeouts_remaining",
    ]
    boolean_columns = [
        "turnover", "score", "possession_switched", "clock_running_at_dead", "timeout_before",
        "label_ctx_pass_depth_eligible", "label_ctx_known_dropback_rpo", "label_ctx_prevent_call", "label_ctx_screen_rpo_charted",
    ]
    for column in integer_columns:
        rows[column] = rows[column].astype("Int64")
    for column in boolean_columns:
        rows[column] = rows[column].astype("boolean")
    for column in rows.select_dtypes(include=["object", "str"]).columns:
        rows[column] = rows[column].astype("string")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pbp-root", type=Path, required=True)
    parser.add_argument("--ftn-root", type=Path, required=True)
    parser.add_argument("--bdb-root", type=Path, required=True, help="BDB files and pinned FTN/player inputs")
    parser.add_argument("--player-crosswalk", type=Path, help="Explicit alternate nflverse player Parquet")
    parser.add_argument("--schedules", type=Path, help="nflverse games CSV for stadium features")
    parser.add_argument("--weather-cache", type=Path, help="Directory containing gamebook_goals.csv and iem/")
    parser.add_argument("--output", type=Path, default=Path("data/dataset/scrimmage.parquet"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/dataset"))
    args = parser.parse_args()
    rows = stabilize_columns(build(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(rows, preserve_index=False)
    pq.write_table(table, args.output)
    schema = [{"column": field.name, "type": str(field.type)} for field in table.schema]
    (args.report_dir / "schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    (args.report_dir / "summary.md").write_text(summary(rows))
    print(f"Wrote {len(rows):,} clean scrimmage snaps to {args.output}")


if __name__ == "__main__":
    main()
