"""Timing-based short/deep labels for sacks and quarterback scrambles."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import linregress

NONTHROW_THRESHOLD_SECONDS = 2.5
NONTHROW_OUTCOMES = ("sack", "scramble")


def _positive(series: pd.Series) -> pd.Series:
    return series.where(np.isfinite(series) & series.gt(0))


def _scramble_yards(rows: pd.DataFrame) -> pd.Series:
    yards = rows.rushing_yards
    return yards.where(np.isfinite(yards)).clip(lower=0)


def usable_live_seconds(rows: pd.DataFrame) -> pd.Series:
    """Use #32 live times where the dead ball did not follow a fumble or lateral.

    After either, the ball stays live past the QB event, so the dead-ball time overstates it.
    """
    loose = rows.fumble.eq(1).fillna(False) | rows.lateral_rush.eq(1).fillna(False)
    return _positive(rows.live_seconds).mask(loose)


@dataclass(frozen=True)
class ScrambleRunDuration:
    intercept: float
    seconds_per_yard: float

    def seconds(self, rows: pd.DataFrame) -> pd.Series:
        return (self.intercept + self.seconds_per_yard * _scramble_yards(rows)).clip(lower=0)


def fit_scramble_run_duration(rows: pd.DataFrame) -> ScrambleRunDuration:
    """Fit live minus tracked start time on BDB scrambles with usable overlap."""
    scrambles = rows.loc[rows.outcome.eq("scramble")]
    observed = usable_live_seconds(scrambles) - _positive(scrambles.tracked_seconds)
    sample = pd.DataFrame({"yards": _scramble_yards(scrambles), "duration": observed.where(observed.gt(0))})
    sample = sample.dropna()
    if sample.yards.nunique() < 2:
        raise ValueError("Scramble calibration requires tracked starts and live times at distinct yardages")
    fit = linregress(sample.yards, sample.duration)
    return ScrambleRunDuration(float(fit.intercept), float(fit.slope))


def label_nonthrows(
    rows: pd.DataFrame, run_duration: ScrambleRunDuration, *, threshold: float = NONTHROW_THRESHOLD_SECONDS,
) -> pd.DataFrame:
    """Keep known run and screen calls, then use timing and the prior for pass depth.

    Return only nonthrows, indexed like the input. The prior label is the more
    likely call for display. Weighted kernel rows still use both prior masses.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("The nonthrow threshold must be positive and finite")
    nonthrows = rows.loc[rows.outcome.isin(NONTHROW_OUTCOMES)]
    tracked = _positive(nonthrows.tracked_seconds)
    participation = _positive(nonthrows.time_to_throw)
    live = usable_live_seconds(nonthrows)
    live = _positive(live.where(nonthrows.outcome.eq("sack"), live - run_duration.seconds(nonthrows)))

    seconds = tracked.combine_first(participation).combine_first(live)
    source = np.select(
        [tracked.notna(), participation.notna(), live.notna()],
        ["bdb_event", "participation", "live_time"],
        default="prior",
    )
    call = nonthrows.get("offensive_action", pd.Series(pd.NA, index=nonthrows.index, dtype="string"))
    fixed = call.isin(["run", "screen"])
    prior = nonthrows.p_deep.astype(float)
    missing_prior = ~fixed & seconds.isna() & ~(np.isfinite(prior) & prior.between(0, 1))
    if missing_prior.any():
        raise ValueError("Each nonthrow without timing requires a finite p_deep prior in [0, 1]")
    deep = seconds.ge(threshold).where(seconds.notna(), prior.ge(0.5))
    label = pd.Series(np.where(deep, "deep_pass", "short_pass"), index=nonthrows.index)
    return pd.DataFrame({
        "nonthrow_seconds": seconds,
        "nonthrow_label": label.mask(fixed, call),
        "timing_source": np.where(fixed & seconds.isna(), "missing", source),
    }, index=nonthrows.index)
