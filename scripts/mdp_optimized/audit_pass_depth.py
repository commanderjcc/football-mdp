"""Run the frozen short versus deep pass-call audit and render aggregate Markdown."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from audit_offensive_actions import (
    DEVELOPMENT,
    HOLDOUT,
    PBP_EXCLUSIONS,
    apply_labels,
    checked_inputs,
    load_plays,
    outcome_strata,
)
from sklearn.metrics import roc_auc_score

from football_transition.core.plays import GAIN_LABELS, gain_bin
from football_transition.mdp_optimized.offensive_actions import bdb_tracking_receiver_depth as legacy
from football_transition.mdp_optimized.offensive_actions.pass_depth import (
    CATEGORICAL,
    KEYS,
    LANDMARKS,
    NUMERIC,
    THRESHOLDS,
    PassDepthClassifier,
    ReadScenario,
    anchor_throws,
    fit_pass_depth,
    hybrid_depth,
    landmark_depths,
    realized_depth,
    route_name_counts,
)
from football_transition.tracking import digest

JOIN = ["game_id", "play_id"]
YEARS = (2022, 2023, 2024, 2025)
SCENARIOS: tuple[ReadScenario, ...] = ("code_1", "dictionary")
FTN = [
    "read_thrown", "is_screen_pass", "is_rpo", "is_throw_away", "is_play_action", "is_motion", "qb_location",
    "n_offense_backfield",
]
PARTICIPATION = ["offense_formation", "offense_personnel"]
EVENTS = {
    "complete": "complete_pass", "incomplete": "incomplete_pass", "sack": "sack", "scramble": "qb_scramble",
    "INT": "interception", "clock stop": "clock_stop",
}
STOP = ["incomplete_pass", "interception", "fumble_lost", "touchdown", "safety", "out_of_bounds"]
RAW_PBP = sorted({
    *JOIN, "season", "season_type", "week", "play_type", "qb_scramble", "sack",
    "air_yards", "yards_gained", "receiver_player_id", "complete_pass", *STOP, *PBP_EXCLUSIONS,
    *(column for column in NUMERIC + CATEGORICAL if column not in FTN + PARTICIPATION and not column.startswith("off_")),
})


def load_season(year: int, pbp_path: Path, participation_path: Path, ftn_path: Path) -> pd.DataFrame:
    pbp = pd.read_parquet(pbp_path, columns=RAW_PBP)
    pbp = pbp.loc[
        pbp.season.eq(year) & pbp.season_type.eq("REG") & pbp.play_type.isin(["run", "pass"])
        & ~pbp[PBP_EXCLUSIONS].eq(1).any(axis=1),
    ].copy()
    pbp["outcome"] = np.select(
        [pbp.qb_scramble.eq(1), pbp.sack.eq(1), pbp.play_type.eq("pass")],
        ["scramble", "sack", "throw"], default="run",
    )
    pbp["clock_stop"] = pbp[STOP].eq(1).any(axis=1)
    ftn = pd.read_parquet(ftn_path, columns=["nflverse_game_id", "nflverse_play_id", *FTN]).rename(
        columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"},
    )
    part = pd.read_parquet(participation_path, columns=["nflverse_game_id", "play_id", *PARTICIPATION]).rename(
        columns={"nflverse_game_id": "game_id"},
    )
    return pbp.merge(ftn.assign(ftn_matched=True), on=JOIN, how="left", validate="1:1").merge(
        part, on=JOIN, how="left", validate="1:1",
    )


def portable_cohort(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.loc[
        rows.outcome.ne("run") & rows.is_screen_pass.eq(False) & rows.is_rpo.eq(False)
    ].copy()


def bdb_cohort(paths: dict[str, Path], pbp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    plays, _, runners, _ = load_plays(paths)
    plays = apply_labels(plays)
    plays["bdb_outcome"] = outcome_strata(plays)
    plays = plays.loc[
        plays.bdb_outcome.isin(["throw", "sack", "scramble"]) & ~plays.conditional & ~plays.charted_screen,
        KEYS + JOIN + ["week", "possessionTeam", "bdb_outcome", "pass_length"],
    ]
    rows = plays.merge(pbp.drop(columns=["week", "outcome"]), how="left", on=JOIN, validate="1:1").rename(
        columns={"bdb_outcome": "outcome"},
    )
    if rows.season.isna().any():
        raise ValueError("Clean BDB play missing from the PBP cohort")
    chart = pd.read_csv(paths["player_play.csv"], usecols=KEYS + ["nflId", "routeRan"])
    runners = runners.merge(chart, on=KEYS + ["nflId"], validate="1:1")
    depths = []
    fixed = []
    for week in DEVELOPMENT + HOLDOUT:
        eligible = rows.loc[rows.week.eq(week), KEYS + ["outcome"]]
        tracking = pd.read_parquet(
            paths[f"tracking_week_{week}.parquet"],
            columns=KEYS + ["nflId", "frameId", "frameType", "club", "playDirection", "x", "event"],
            filters=[("frameType", "in", ["SNAP", "AFTER_SNAP"])],
        ).merge(eligible[KEYS], on=KEYS, validate="m:1")
        points = legacy.depth_time_points(tracking.loc[tracking.club.eq("football")], eligible)
        measured = legacy.route_runner_depths(
            tracking.merge(runners[KEYS + ["nflId"]], on=KEYS + ["nflId"], validate="m:1"), points,
        )
        depths.append(measured[KEYS + ["mean_depth"]].rename(columns={"mean_depth": "legacy_depth"}))
        fixed.append(landmark_depths(tracking, eligible, runners))
    rows = rows.merge(pd.concat(depths), on=KEYS, how="left", validate="1:1")
    rows["legacy"] = rows.legacy_depth.ge(legacy.LONG_DEPTH_YARDS).astype(float).where(rows.legacy_depth.notna())
    return rows, pd.concat(fixed, ignore_index=True), route_name_counts(runners)


def split(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return rows.loc[rows.week.isin(DEVELOPMENT)], rows.loc[rows.week.isin(HOLDOUT)]


def table(headers: list, rows: list) -> None:
    print("| " + " | ".join(map(str, headers)) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def decimal(value: float) -> str:
    return f"{value:.3f}" if np.isfinite(value) else "—"


def pct(value: float) -> str:
    return f"{value:.1%}" if np.isfinite(value) else "—"


def group_code(rows: pd.DataFrame) -> pd.Series:
    return rows.read_thrown.str.strip().fillna("blank").replace("", "blank").where(
        rows.ftn_matched.eq(True), "unjoined",
    )


def read_diagnostics(portable: pd.DataFrame, bdb: pd.DataFrame) -> None:
    print("## FTN read coding and the #16 disagreements\n")
    cohort = portable.loc[portable.week.isin(HOLDOUT)].copy()
    cohort["code"] = group_code(cohort)
    cohort["targeted_throw"] = cohort.outcome.eq("throw") & cohort.receiver_player_id.notna()
    stats = cohort.groupby(["season", "code"]).agg(
        rows=("outcome", "size"), targets=("targeted_throw", "sum"),
        runs=("outcome", lambda o: o.eq("run").sum()), sacks=("sack", "sum"),
    )
    table(["Season", "Raw code", "Clean rows", "Named targets", "Runs", "Sacks"], [
        [season, code, *values] for (season, code), values in zip(stats.index, stats.to_numpy(dtype=int), strict=True)
    ])
    print("Legacy-long disagreements within measured, non-screen/non-RPO realized-short throws. "
          "The nflverse pass-length reference matches the earlier study.\n")
    counts = []
    for name, part in zip(("Development", "Holdout"), split(bdb), strict=True):
        short = part.loc[part.outcome.eq("throw") & part.pass_length.eq("short") & part.legacy.notna()]
        codes = group_code(short)
        disagree = short.legacy.eq(1)
        for code in sorted(codes.unique()):
            take = codes.eq(code)
            counts.append([name, code, int(take.sum()), int((take & disagree).sum()), pct(disagree[take].mean())])
        for caption, code in (("CHK + 2 (code 1 scenario)", "2"), ("CHK + 1 (dictionary)", "1")):
            take = codes.isin(["CHK", code])
            counts.append([name, caption, int(take.sum()), int((take & disagree).sum()),
                           f"{pct(take.mean())} of short / {pct(take[disagree].mean())} of disagreements"])
    table(["Split", "Read code", "Realized short", "Legacy long", "Share"], counts)
    print("Held-out throw-depth agreement within FTN anchor strata, on rows with legacy depth. "
          "The final column is the Spearman correlation with continuous air yards.\n")
    agreement = []
    held = split(bdb)[1]
    for scenario in SCENARIOS:
        anchors = held.loc[anchor_throws(held, scenario) & held.legacy.notna()]
        for code, group in anchors.groupby(group_code(anchors)):
            for threshold in THRESHOLDS:
                actual = group.air_yards.ge(threshold)
                auc = roc_auc_score(actual, group.legacy_depth) if actual.nunique() == 2 else np.nan
                rho = group.legacy_depth.corr(group.air_yards, method="spearman") if len(group) > 1 else np.nan
                agreement.append([
                    scenario, code, threshold, len(group), pct(actual.mean()),
                    pct(group.legacy.eq(actual).mean()), decimal(auc), decimal(rho),
                ])
    table(["Scenario", "Read", "Cut", "N", "Realized deep", "Agreement", "AUC", "Spearman ρ"], agreement)


def game_ci(values: pd.DataFrame, grouping: pd.Series) -> np.ndarray:
    """Whole-game bootstrap for ratios of sums; final column is the common denominator."""
    totals = values.groupby(grouping).sum().to_numpy(dtype=float)
    rng = np.random.default_rng(20221202)
    draw = rng.multinomial(len(totals), np.full(len(totals), 1 / len(totals)), size=2_000)
    samples = draw @ totals
    supported = samples[:, -1] > 0
    return np.quantile(samples[supported, :-1] / samples[supported, -1:], [0.025, 0.975], axis=0)


def interval(limits: np.ndarray, formatter) -> str:
    return f"[{formatter(limits[0])}, {formatter(limits[1])}]"


def loss(actual: pd.Series, p) -> pd.Series:
    probability = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.where(actual, np.log(probability), np.log1p(-probability))


def score(
    rows: pd.DataFrame, probability: pd.Series, threshold: int, prevalence: float,
    control: pd.Series | None = None,
) -> list:
    actual = rows.air_yards.ge(threshold)
    nll = loss(actual, probability)
    gains = {"base gain": loss(actual, prevalence) - nll}
    if control is not None:
        gains["control gain"] = loss(actual, control) - nll
    if rows.empty:
        return [0, *(["—"] * 6), *(["—"] if control is not None else [])]
    ci = game_ci(pd.DataFrame(gains, index=rows.index).assign(n=1), rows.game_id)
    auc = roc_auc_score(actual, probability) if actual.nunique() == 2 else np.nan
    return [
        len(rows), pct(actual.mean()), pct(probability.mean()), decimal(nll.mean()),
        decimal(((probability - actual) ** 2).mean()), decimal(auc),
        *[f"{decimal(values.mean())} {interval(ci[:, i], decimal)}" for i, values in enumerate(gains.values())],
    ]


def film_group(rows: pd.DataFrame) -> pd.Series:
    return ("throw " + group_code(rows)).where(
        ~rows.is_throw_away.eq(True), "throwaway",
    ).where(rows.outcome.eq("throw"), rows.outcome)


def outcome_comparison(rows: pd.DataFrame, probabilities: dict[str, pd.Series]) -> tuple[list, list]:
    summaries, distributions = [], []
    bins = pd.Series(gain_bin(rows.yards_gained), index=rows.index)
    for label, p in probabilities.items():
        for call, weight in (("short", 1 - p), ("deep", p)):
            n = weight.sum()
            yards = rows.yards_gained
            yards_mass = weight[yards.notna()].sum()
            event_rates = [(weight * rows[name].eq(1)).sum() / n if n else np.nan for name in EVENTS.values()]
            summaries.append([
                label, call, int(p.notna().sum()), f"{n:.1f}",
                decimal((weight * yards).sum() / yards_mass if yards_mass else np.nan), *map(pct, event_rates),
            ])
            distributions.append([
                label, call, *[pct(weight[bins.eq(bin_name)].sum() / yards_mass if yards_mass else np.nan)
                               for bin_name in GAIN_LABELS],
            ])
    return summaries, distributions


def allocation_sensitivity(rows: pd.DataFrame, probabilities: dict[str, pd.Series]) -> list:
    summary = []
    for label, p in probabilities.items():
        for multiplier in (0.5, 1.0, 2.0):
            shifted = p.where(rows.outcome.eq("throw"), multiplier * p / (1 - p + multiplier * p))
            for call, weight in (("short", 1 - shifted), ("deep", shifted)):
                numerators = pd.DataFrame({
                    outcome: weight * rows.outcome.eq(outcome) for outcome in ("sack", "scramble")
                })
                denominator = weight.sum()
                rates = numerators.sum().to_numpy() / denominator
                ci = game_ci(numerators.assign(weight=weight), rows.game_id)
                summary.append([
                    label, multiplier, call,
                    *[f"{pct(rate)} {interval(ci[:, i], pct)}" for i, rate in enumerate(rates)],
                ])
    return summary


def align_tracking(rows: pd.DataFrame, predictions: pd.Series) -> pd.Series:
    return pd.Series(
        predictions.reindex(pd.MultiIndex.from_frame(rows[KEYS])).to_numpy(), index=rows.index,
    )


def write_predictions(
    destination: Path, portable_rows: pd.DataFrame, bdb: pd.DataFrame,
    classifier: PassDepthClassifier, tracking_prediction: pd.Series, scenario: ReadScenario, threshold: int,
) -> None:
    """Save experimental proxies locally, keeping their source and information split visible."""
    for cohort, rows in (("portable", portable_rows), ("bdb", bdb)):
        result = rows[JOIN + ["season", "week"]].copy()
        result["split"] = np.select(
            [rows.week.isin(DEVELOPMENT), rows.week.isin(HOLDOUT)],
            ["development", "holdout"], default="unscored",
        )
        result["p_deep_portable"] = classifier.predict(rows)
        result["p_deep_anchor_hybrid"] = hybrid_depth(rows, result.p_deep_portable, threshold, scenario)
        result["is_anchor"] = anchor_throws(rows, scenario)
        if cohort == "bdb":
            result["p_deep_tracking"] = align_tracking(rows, tracking_prediction)
            result["p_deep_tracking_with_fallback"] = result.p_deep_tracking.fillna(result.p_deep_portable)
        result.to_parquet(destination / f"{cohort}_{scenario}_{threshold}.parquet", index=False)


def evaluate(
    plays: pd.DataFrame, bdb: pd.DataFrame, fixed: pd.DataFrame, names: pd.DataFrame,
    predictions_dir: Path | None = None,
) -> None:
    portable_rows = portable_cohort(plays)
    portable_train, portable_hold = split(portable_rows)
    bdb_train, bdb_hold = split(bdb)
    print("## Cohort and tracking coverage\n")
    table(["Season", "Holdout dropbacks before screen/RPO filter", "Unjoined FTN", "Screen or RPO",
           "Portable cohort", "Training cohort"], [
        [year, len(rows), int((~rows.ftn_matched.eq(True)).sum()),
         int((rows.is_screen_pass.eq(True) | rows.is_rpo.eq(True)).sum()),
         int(portable_hold.season.eq(year).sum()), int(portable_train.season.eq(year).sum())]
        for year in YEARS
        for rows in [plays.loc[plays.season.eq(year) & plays.week.isin(HOLDOUT) & plays.outcome.ne("run")]]
    ])
    landmarks = fixed.merge(names, on=KEYS, validate="m:1")
    table(["Split", "Outcome", "Total", "Legacy", *[f"{f / 10:.1f} s" for f in LANDMARKS]], [
        [split_name, outcome, len(rows), int(rows.legacy.notna().sum()),
         *[len(rows.merge(landmarks.loc[landmarks.offset.eq(frame), KEYS], on=KEYS, validate="1:1"))
           for frame in LANDMARKS]]
        for split_name, part in (("Development", bdb_train), ("Holdout", bdb_hold))
        for outcome, rows in part.groupby("outcome")
    ])
    print(f"The BDB holdout has {len(bdb_hold):,} dropbacks in {bdb_hold.game_id.nunique()} games, "
          f"including {int((~bdb_hold.ftn_matched.eq(True)).sum())} without FTN.\n")
    score_rows = []
    tracking_scores = []
    tracking_features = {
        frame: bdb.merge(landmarks.loc[landmarks.offset.eq(frame)], on=KEYS, validate="1:1")
        for frame in LANDMARKS
    }
    output = []
    for scenario in SCENARIOS:
        for threshold in THRESHOLDS:
            portable = fit_pass_depth(portable_train, threshold, scenario)
            for year in YEARS:
                rows = portable_hold.loc[portable_hold.season.eq(year)]
                anchors = rows.loc[anchor_throws(rows, scenario)]
                score_rows.append([
                    scenario, threshold, year, *score(anchors, portable.predict(anchors), threshold,
                                                      portable.prevalence),
                ])
            p_portable = portable.predict(bdb_hold)
            tracking_prediction = pd.Series(dtype=float)
            for frame, feature_rows in tracking_features.items():
                train, hold = split(feature_rows)
                anchors = hold.loc[anchor_throws(hold, scenario)]
                train_anchors = train.loc[anchor_throws(train, scenario)]
                if train_anchors.air_yards.ge(threshold).nunique() != 2:
                    tracking_scores.append([
                        scenario, threshold, frame / 10, len(train_anchors), len(anchors), *(["—"] * 7),
                    ])
                    continue
                fit = fit_pass_depth(train, threshold, scenario, with_tracking=True)
                control = fit_pass_depth(train, threshold, scenario)
                tracking_scores.append([
                    scenario, threshold, frame / 10, len(train_anchors),
                    *score(anchors, fit.predict(anchors), threshold, fit.prevalence, control.predict(anchors)),
                ])
                if frame == LANDMARKS[0]:
                    tracking_prediction = feature_rows[KEYS].assign(
                        probability=fit.predict(feature_rows),
                    ).set_index(KEYS).probability
            p_tracking = align_tracking(bdb_hold, tracking_prediction)
            if predictions_dir is not None:
                write_predictions(predictions_dir, portable_rows, bdb, portable, tracking_prediction,
                                  scenario, threshold)
            output.append((scenario, threshold, portable, p_portable, p_tracking))

    score_headers = ["Anchor N", "Observed deep", "Mean p(deep)", "Log loss", "Brier", "AUC", "Gain vs prevalence"]
    print("## Held-out anchor prediction\n")
    print("Gains are reductions in log loss, with 95% game-bootstrap intervals. "
          "These scores measure realized throw-depth prediction on anchors.\n")
    table(["Scenario", "Cut", "Season", *score_headers], score_rows)
    print("Tracking landmark scores use exactly the same held-out anchor rows as their portable controls. "
          "Unavailable scores indicate a single-class development cohort or no scored anchors.\n")
    table(["Scenario", "Cut", "Seconds", "Train N", *score_headers, "Gain vs portable control"], tracking_scores)

    print("## Probability assignment and outcome comparisons\n")
    print("Rate denominators include all assigned dropbacks. Assigned is the number of plays with a "
          "label or probability. Mass is the sum of the weights for the call. An outcome-triggered "
          "clock stop includes out of bounds and ready-for-play clock restarts.\n")
    outcome_headers = ["Definition", "Call", "Assigned", "Mass", "Mean yards", *EVENTS]
    for scenario, threshold, portable, p_portable, p_tracking in output:
        print(f"### {scenario}, {threshold} yards\n")
        p_fixed = p_tracking.fillna(p_portable)
        p_hybrid = hybrid_depth(bdb_hold, p_portable, threshold, scenario)
        probabilities = {
            "A. Realized": realized_depth(bdb_hold, threshold),
            "B. Anchor + portable": p_hybrid,
            "C. Tracking + fallback": p_fixed,
            "D. Legacy #16": bdb_hold.legacy,
        }
        groups = []
        for name, rows in bdb_hold.groupby(film_group(bdb_hold)):
            groups.append([name, len(rows), int(anchor_throws(rows, scenario).sum()),
                           int(p_tracking[rows.index].notna().sum()), pct(p_portable[rows.index].mean()),
                           pct(p_fixed[rows.index].mean()), pct(p_hybrid[rows.index].mean())])
        print("BDB holdout predictions by observed outcome or raw FTN read code.\n")
        table(["Group", "N", "Anchors", "Tracking used", "Portable", "C. Tracking + fallback",
               "B. Anchor + portable"], groups)
        print("BDB holdout, all eligible dropbacks.\n")
        summary, yards = outcome_comparison(bdb_hold, probabilities)
        table(outcome_headers, summary)
        table(["Definition", "Call", "<−10", "−10:−6", "−5:−2", "−1", "0", "1", "2", "3", "4", "5:6", "7:9",
               "10:14", "15:19", "20:29", "30:39", "40:59", "60+"], yards)
        common = pd.DataFrame(probabilities).notna().all(axis=1)
        print("BDB holdout, common support across all definitions. Nonthrows are absent here by construction.\n")
        table(outcome_headers, outcome_comparison(
            bdb_hold.loc[common], {name: p.loc[common] for name, p in probabilities.items()},
        )[0])
        print("Sack and scramble allocation sensitivity on the BDB holdout, with 95% game-bootstrap intervals.\n")
        table(["Definition", "Odds multiplier on nonthrows", "Call", "Sack rate", "Scramble rate"],
              allocation_sensitivity(bdb_hold, {
                  name: p for name, p in probabilities.items() if name.startswith(("B.", "C."))
              }))
        print("Portable holdout, all eligible dropbacks.\n")
        portable_summary = []
        portable_sensitivity = []
        for year, rows in portable_hold.groupby("season"):
            prediction = portable.predict(rows)
            hybrid = hybrid_depth(rows, prediction, threshold, scenario)
            table_inputs = {
                "A. Realized": realized_depth(rows, threshold),
                "B. Anchor + portable": hybrid,
                "Portable only": prediction,
            }
            portable_summary.extend([year, *line] for line in outcome_comparison(rows, table_inputs)[0])
            for name, p in (("B. Anchor + portable", hybrid), ("Portable only", prediction)):
                for line in allocation_sensitivity(rows, {name: p}):
                    if line[1] == 1:
                        portable_sensitivity.append([year, line[0], *line[2:]])
        table(["Season", *outcome_headers], portable_summary)
        table(["Season", "Definition", "Call", "Sack rate (95% CI)", "Scramble rate (95% CI)"], portable_sensitivity)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bdb-root", type=Path, required=True)
    parser.add_argument("--pbp-root", type=Path, required=True)
    parser.add_argument("--ftn-root", type=Path, required=True)
    parser.add_argument("--ftn-2025", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, help="Optional per-play output under ignored data/")
    args = parser.parse_args()
    if args.predictions_dir is not None:
        args.predictions_dir = args.predictions_dir.resolve()
        if not args.predictions_dir.is_relative_to((Path(__file__).resolve().parents[2] / "data").resolve()):
            parser.error("--predictions-dir must be under the repository's ignored data/ directory")
        args.predictions_dir.mkdir(parents=True, exist_ok=True)
    inputs = {
        year: (
            args.pbp_root / f"play_by_play_{year}.parquet",
            args.pbp_root / f"pbp_participation_{year}.parquet",
            args.ftn_root / f"ftn_charting_{year}.parquet" if year != 2025 else args.ftn_2025,
        )
        for year in YEARS
    }
    paths = checked_inputs(args.bdb_root, args.bdb_root / "play_by_play_2022.parquet")
    for path in (inputs[2022][0], inputs[2022][2]):
        if digest(path) != digest(paths[path.name]):
            raise ValueError(f"The 2022 BDB and portable inputs disagree: {path.name}")
    plays = pd.concat([load_season(year, *input_paths) for year, input_paths in inputs.items()], ignore_index=True)
    bdb, depths, names = bdb_cohort(paths, plays.loc[plays.season.eq(2022)])
    read_diagnostics(plays, bdb)
    evaluate(plays, bdb, depths, names, args.predictions_dir)
    print("## Input hashes\n")
    print("BDB source files are verified against [the #16 manifest](../offensive-actions/inputs.json). "
          "The portable inputs used for this run are listed below.\n")
    table(["File", "SHA-256"], [[path.name, digest(path)] for files in inputs.values() for path in files])


if __name__ == "__main__":
    main()
