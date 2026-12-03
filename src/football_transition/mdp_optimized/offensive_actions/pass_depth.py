"""Retrospective short/deep pass proxies, with explicit FTN coding assumptions."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from football_transition.core.presnap import offense_counts
from football_transition.mdp_optimized.offensive_actions.bdb_tracking_receiver_depth import (
    KEYS,
    NO_THROW_EVENTS,
    RELEASE,
)

ReadScenario = Literal["code_1", "dictionary"]
LANDMARKS = (10, 15, 20, 25)
THRESHOLDS = (15, 20)
DEPTH_COLUMNS = ["deepest", "second_deepest", "mean_depth"]
ROUTE_NAMES = ("ANGLE", "CORNER", "CROSS", "FLAT", "GO", "HITCH", "IN", "OUT", "POST", "SCREEN", "SLANT", "WHEEL")
ROUTE_COLUMNS = [f"route_{name}" for name in ROUTE_NAMES]
NUMERIC = [
    "down", "ydstogo", "yardline_100", "qtr", "half_seconds_remaining", "score_differential",
    "shotgun", "no_huddle", "off_rb", "off_te", "off_wr", "off_ol",
    "is_play_action", "is_motion", "n_offense_backfield",
]
CATEGORICAL = ["offense_formation", "qb_location"]


def anchor_throws(plays: pd.DataFrame, scenario: ReadScenario) -> pd.Series:
    """Select observed throw depths usable as training proxies under one read mapping."""
    code = plays.read_thrown.astype("string").str.strip()
    match scenario:
        case "code_1":
            primary = code.eq("1")
        case "dictionary":
            primary = code.eq("0") | (plays.season.eq(2022) & (code.isna() | code.eq("")))
        case _:
            raise ValueError(f"Unrecognized FTN read scenario: {scenario!r}")
    return (
        plays.outcome.eq("throw")
        & plays.ftn_matched.eq(True)
        & plays.is_screen_pass.eq(False)
        & plays.is_rpo.eq(False)
        & plays.is_throw_away.eq(False)
        & (primary | code.eq("DES")).fillna(False)
        & np.isfinite(plays.air_yards)
    ).fillna(False).astype(bool)


def realized_depth(plays: pd.DataFrame, threshold: int) -> pd.Series:
    """Hard label for throws with an observed air-yard distance, unknown elsewhere."""
    return plays.air_yards.ge(threshold).astype(float).where(
        plays.outcome.eq("throw") & np.isfinite(plays.air_yards),
    )


def hybrid_depth(plays: pd.DataFrame, probability: pd.Series, threshold: int, scenario: ReadScenario) -> pd.Series:
    """Use realized depth on anchors and model probabilities everywhere else."""
    return probability.where(~anchor_throws(plays, scenario), realized_depth(plays, threshold))


def tracking_endpoints(tracking: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    """Return snap and earliest compatible post-snap endpoint for observed dropbacks."""
    group_events = {"throw": RELEASE, **NO_THROW_EVENTS}
    outcome_events = frozenset().union(*group_events.values())
    terminal_events = outcome_events | {"fumble", "fumble_offense_recovered", "fumble_defense_recovered"}
    ball = tracking.loc[tracking.club.eq("football")]
    snaps = ball.loc[
        ball.frameType.eq("SNAP") & ball.playDirection.isin(["left", "right"]) & np.isfinite(ball.x),
        KEYS + ["frameId", "x", "playDirection"],
    ].rename(columns={"frameId": "snap", "x": "line"})
    snaps = snaps.loc[~snaps.duplicated(KEYS, keep=False)]
    snaps["sign"] = np.where(snaps.playDirection.eq("right"), 1, -1)
    times = snaps.merge(plays[KEYS + ["outcome"]], on=KEYS, validate="1:1")
    events = tracking.loc[tracking.event.isin(terminal_events), KEYS + ["frameId", "event"]].drop_duplicates()
    events = events.merge(times[KEYS + ["snap", "outcome"]], on=KEYS, validate="m:1")
    events = events.loc[events.frameId.ge(events.snap)]
    expected = pd.concat([
        events.loc[events.outcome.eq(outcome) & events.event.isin(markers), KEYS + ["frameId"]]
        for outcome, markers in group_events.items()
    ]).drop_duplicates()
    expected = expected.loc[~expected.duplicated(KEYS, keep=False)].rename(columns={"frameId": "expected"})
    observed = events.loc[events.event.isin(outcome_events)]
    observed = observed.merge(expected, on=KEYS, validate="m:1")
    incompatible = pd.concat([
        observed.loc[
            observed.outcome.eq(outcome) & ~observed.event.isin(markers)
            & observed.frameId.le(observed.expected),
            KEYS,
        ]
        for outcome, markers in group_events.items()
    ]).drop_duplicates()
    expected = expected.merge(incompatible.assign(ambiguous=True), on=KEYS, how="left", validate="1:1")
    expected = expected.loc[~expected.ambiguous.eq(True), KEYS + ["expected"]]
    end = events.groupby(KEYS).frameId.min().rename("end").reset_index()
    return times.merge(expected, on=KEYS, validate="1:1").merge(end, on=KEYS, validate="1:1")


def landmark_depths(
    tracking: pd.DataFrame, plays: pd.DataFrame, runners: pd.DataFrame,
    *, offsets: tuple[int, ...] = LANDMARKS, endpoints: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Long table of exact, fully observed pre-endpoint route-runner landmarks.

    Tracking contains SNAP and AFTER_SNAP rows. The expected endpoint is
    required because absence of an event is insufficient evidence of survival.
    Endpoint frames, availability flags and times are never returned as features.
    """
    times = tracking_endpoints(tracking, plays) if endpoints is None else endpoints
    times = times.merge(pd.DataFrame({"offset": offsets}), how="cross")
    times["frameId"] = times.snap + times.offset
    times = times.loc[times.frameId.lt(times.end), KEYS + ["offset", "frameId", "line", "sign"]]

    counts = runners.groupby(KEYS).nflId.nunique().rename("expected_runners")
    at = tracking.loc[np.isfinite(tracking.x), KEYS + ["nflId", "frameId", "x"]].merge(
        runners[KEYS + ["nflId"]], on=KEYS + ["nflId"], validate="m:1",
    ).merge(times, on=KEYS + ["frameId"], validate="m:1")
    group = KEYS + ["offset"]
    at["depth"] = at.sign * (at.x - at.line)
    at = at.sort_values("depth", ascending=False)
    at["rank"] = at.groupby(group).cumcount()
    stats = at.groupby(group).agg(
        deepest=("depth", "first"),
        mean_depth=("depth", "mean"),
        measured=("nflId", "nunique"),
        rows=("nflId", "size"),
    ).join(at.loc[at["rank"].eq(1)].set_index(group).depth.rename("second_deepest"))
    stats = stats.join(counts, on=KEYS)
    full = stats.measured.eq(stats.expected_runners) & stats.rows.eq(stats.measured) & stats.measured.ge(2)
    return stats.loc[full, DEPTH_COLUMNS].reset_index()


def route_name_counts(runners: pd.DataFrame) -> pd.DataFrame:
    """Count each charted route; omit plays without a full set of route names."""
    named = runners.routeRan.astype("string").str.strip().str.upper().replace("", pd.NA)
    complete = named.isin(ROUTE_NAMES).groupby([runners[k] for k in KEYS]).transform("all")
    rows = runners.loc[complete, KEYS].assign(route=named[complete])
    return (
        rows.groupby(KEYS + ["route"]).size().unstack(fill_value=0)
        .reindex(columns=ROUTE_NAMES, fill_value=0).add_prefix("route_").reset_index()
    )


def _has_tracking(plays: pd.DataFrame) -> pd.Series:
    depths = plays.reindex(columns=DEPTH_COLUMNS).astype(float)
    routes = plays.reindex(columns=ROUTE_COLUMNS).astype(float)
    return (
        np.isfinite(depths).all(axis=1) & np.isfinite(routes).all(axis=1)
        & routes.ge(0).all(axis=1) & routes.sum(axis=1).ge(2)
    )


def _design_features(plays: pd.DataFrame, route_columns: tuple[str, ...], *, with_tracking: bool) -> pd.DataFrame:
    counts = plays.offense_personnel.map(offense_counts)
    features = plays.reindex(columns=NUMERIC + CATEGORICAL)
    for name in ("off_rb", "off_te", "off_wr", "off_ol"):
        features[name] = counts.map(lambda value, column=name: value[column] if value is not None else np.nan)
    for name in NUMERIC:
        features[name] = pd.to_numeric(features[name], errors="coerce").astype(float)
    for name in CATEGORICAL:
        features[name] = features[name].astype("string").str.strip().fillna("")
    if with_tracking:
        columns = DEPTH_COLUMNS + list(route_columns)
        features[columns] = plays.reindex(columns=columns).astype(float)
    return features


@dataclass(frozen=True)
class PassDepthClassifier:
    """Fitted probability of a deep proxy target, with a fixed feature allowlist."""

    pipeline: Pipeline
    prevalence: float
    with_tracking: bool
    route_columns: tuple[str, ...]

    def predict(self, plays: pd.DataFrame) -> pd.Series:
        """Predict P(deep) on supported rows, leaving incomplete tracking unsupported."""
        features = _design_features(plays, self.route_columns, with_tracking=self.with_tracking)
        supported = _has_tracking(plays) if self.with_tracking else np.ones(len(features), dtype=bool)
        result = pd.Series(np.nan, index=plays.index, dtype=float)
        if supported.any():
            result.loc[supported] = self.pipeline.predict_proba(features.loc[supported])[:, 1]
        return result


def fit_pass_depth(
    plays: pd.DataFrame, threshold: int, scenario: ReadScenario, *, with_tracking: bool = False,
) -> PassDepthClassifier:
    """Fit on proxy anchors in the supplied development cohort."""
    anchors = plays.loc[anchor_throws(plays, scenario)]
    if with_tracking:
        anchors = anchors.loc[_has_tracking(anchors)]
    route_columns = tuple(sorted(
        name for name in ROUTE_COLUMNS if with_tracking and name in anchors and anchors[name].gt(0).any()
    ))
    features = _design_features(anchors, route_columns, with_tracking=with_tracking)
    target = anchors.air_yards.ge(threshold)
    if target.nunique() != 2:
        raise ValueError("Pass-depth fit requires short and deep development anchors")
    numeric = NUMERIC + (DEPTH_COLUMNS + list(route_columns) if with_tracking else [])
    # An entirely missing development feature would become a constant zero.
    numeric = [name for name in numeric if features[name].notna().any()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(StandardScaler(), SimpleImputer(strategy="constant", fill_value=0)), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = make_pipeline(preprocess, LogisticRegression(C=1, max_iter=1000))
    model.fit(features, target)
    return PassDepthClassifier(model, float(target.mean()), with_tracking, route_columns)
