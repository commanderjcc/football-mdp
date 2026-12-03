"""Coverage, calibration, and rate diagnostics for timing-based nonthrow labels."""

from pathlib import Path

import numpy as np
import pandas as pd
from audit_pass_depth import JOIN, THRESHOLDS, pct, table
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from football_transition.core.live_time import live_time_labels
from football_transition.mdp_optimized.offensive_actions.latent_pass_depth import weighted_pass_rows
from football_transition.mdp_optimized.offensive_actions.nonthrow_pass_depth import (
    NONTHROW_OUTCOMES,
    NONTHROW_THRESHOLD_SECONDS,
    ScrambleRunDuration,
    fit_scramble_run_duration,
    label_nonthrows,
    usable_live_seconds,
)
from football_transition.mdp_optimized.offensive_actions.pass_depth import anchor_throws


def load_live_times(root: Path, years: range) -> pd.DataFrame:
    seasons = []
    for year in years:
        raw = pd.read_parquet(root / f"play_by_play_{year}.parquet")
        if "end_clock_time" not in raw:
            raw["end_clock_time"] = None
        # Compute #32 labels before narrowing to the dropback cohort.
        live = live_time_labels(raw)[JOIN + ["live_seconds"]]
        nonthrows = raw.loc[raw[["sack", "qb_scramble"]].eq(1).any(axis=1), JOIN + ["rushing_yards", "fumble", "lateral_rush"]]
        seasons.append(nonthrows.merge(live, on=JOIN, validate="1:1"))
    return pd.concat(seasons, ignore_index=True)


def audit_throw_time(rows: pd.DataFrame) -> None:
    print("### Throw time by observed air yards\n")
    throws = rows.loc[rows.outcome.eq("throw") & np.isfinite(rows.air_yards)]
    summaries = []
    for name, cohort in (("Primary proxy", throws.loc[anchor_throws(throws, "code_1")]), ("All", throws)):
        for source, column in (("NGS", "time_to_throw"), ("BDB", "tracked_seconds")):
            sample = cohort.loc[np.isfinite(cohort[column]) & cohort[column].gt(0)]
            for cut in THRESHOLDS:
                is_deep = sample.air_yards.ge(cut)
                model = LogisticRegression(C=np.inf, l1_ratio=0).fit(sample[[column]], is_deep)
                share = is_deep.mean()
                crossing = (logit(share) - model.intercept_[0]) / model.coef_[0, 0]
                quartiles = [
                    " / ".join(f"{value:.2f}" for value in sample.loc[mask, column].quantile([.25, .5, .75]))
                    for mask in (~is_deep, is_deep)
                ]
                summaries.append([name, source, cut, len(sample), pct(share), *quartiles, f"{crossing:.2f}"])
    table(["Throws", "Source", "Air-yard cut", "N", "Deep share",
           "Short Q1 / median / Q3 (s)", "Deep Q1 / median / Q3 (s)", "Crossing (s)"], summaries)


def error_summary(name: str, truth: pd.Series, estimate: pd.Series) -> list:
    error = estimate - truth
    changed = estimate.ge(NONTHROW_THRESHOLD_SECONDS).ne(truth.ge(NONTHROW_THRESHOLD_SECONDS))
    return [name, len(error), f"{error.mean():+.2f}", f"{error.abs().mean():.2f}",
            f"{np.sqrt(error.pow(2).mean()):.2f}", pct(error.abs().le(.5).mean()), pct(changed.mean())]


def audit_live_time(rows: pd.DataFrame, run_duration: ScrambleRunDuration) -> None:
    print("### Live-time validation against BDB\n")
    print(f"Run duration = {run_duration.intercept:.3f} + {run_duration.seconds_per_yard:.3f} "
          "× nonnegative scramble yards (seconds, floored at zero).\n")
    overlap = rows.loc[rows.tracked_seconds.gt(0) & rows.live_seconds.gt(0)]
    sacks = overlap.loc[overlap.outcome.eq("sack")]
    clean_sacks = sacks.loc[usable_live_seconds(sacks).notna()]
    scrambles = overlap.loc[
        overlap.outcome.eq("scramble") & usable_live_seconds(overlap).gt(overlap.tracked_seconds)
        & np.isfinite(overlap.rushing_yards),
    ]
    held_out = []
    for week, group in scrambles.groupby("week"):
        fit = fit_scramble_run_duration(scrambles.loc[scrambles.week.ne(week)])
        held_out.append(group.live_seconds - fit.seconds(group))
    table(["Comparison", "N", "Bias (s)", "MAE (s)", "RMSE (s)", "Within 0.5 s", "Different timing label"], [
        error_summary("Sacks, all overlap", sacks.tracked_seconds, sacks.live_seconds),
        error_summary("Sacks, usable live time", clean_sacks.tracked_seconds, clean_sacks.live_seconds),
        error_summary("Scrambles, held-out weeks", scrambles.tracked_seconds,
                      pd.concat(held_out).reindex(scrambles.index)),
    ])


def audit_coverage(rows: pd.DataFrame, labels: pd.DataFrame) -> None:
    print("### Timing-source coverage\n")
    nonthrows = rows.loc[labels.index, ["season", "outcome", "eligibility"]].join(labels)
    sources = ["bdb_event", "participation", "live_time", "prior", "missing"]
    table(["Season", "Outcome", "Total", "Outside binary kernel", "BDB", "Participation", "Live time", "Prior",
           "Missing"], [
        [season, outcome, len(group), group.eligibility.ne("short_deep_candidate").sum(),
         *group.timing_source.value_counts().reindex(sources, fill_value=0)]
        for (season, outcome), group in nonthrows.groupby(["season", "outcome"])
    ])


def audit_rates(rows: pd.DataFrame, run_duration: ScrambleRunDuration) -> None:
    print("### Action-conditional rates and timing sensitivity\n")
    summaries = []
    for threshold in (NONTHROW_THRESHOLD_SECONDS - .5, NONTHROW_THRESHOLD_SECONDS,
                      NONTHROW_THRESHOLD_SECONDS + .5):
        labels = label_nonthrows(rows, run_duration, threshold=threshold)
        weights = weighted_pass_rows(rows[["season", "outcome", "p_deep"]].join(labels))
        for season, group in weights.groupby("season"):
            rates = group.groupby(["offense_action", "outcome"]).weight.sum().unstack(fill_value=0)
            rates = rates.div(rates.sum(axis=1), axis=0)
            cells = rates.loc[["short_pass", "deep_pass"], list(NONTHROW_OUTCOMES)].to_numpy().T.ravel()
            summaries.append([season, f"{threshold:.1f}", *(pct(cell) for cell in cells)])
    table(["Season", "T (s)", "Short sack", "Deep sack", "Short scramble", "Deep scramble"],
          sorted(summaries))
