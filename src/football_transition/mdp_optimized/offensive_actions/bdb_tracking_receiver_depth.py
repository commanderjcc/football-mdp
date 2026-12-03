"""Short/long pass labels from tracked route-runner depth when the ball crosses the line of scrimmage."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from football_transition.mdp_optimized.offensive_actions.bdb_route_rules import (
    OffensiveAction,
    RunDirection,
    charted_run_direction,
)

KEYS = ["gameId", "playId"]
# Fixed on 2022 weeks 1–6: the balanced-accuracy-optimal cut against nflverse deep throws.
LONG_DEPTH_YARDS = 8.6
# Median snap-to-crossing time of development throws whose ball crossed the line in flight, in 0.1 s frames.
NO_THROW_CAP_FRAMES = 32
RELEASE = frozenset({"pass_forward", "pass_shovel"})
ARRIVAL = frozenset({
    "pass_arrived", "pass_outcome_caught", "pass_outcome_incomplete", "pass_outcome_interception",
    "pass_outcome_touchdown",
})
NO_THROW_EVENTS = {"sack": frozenset({"qb_sack", "qb_strip_sack"}), "scramble": frozenset({"run"})}


@dataclass(frozen=True)
class TrackedLabel:
    action: OffensiveAction | None
    evidence: str
    run_direction: RunDirection | None = None


def depth_time_points(ball: pd.DataFrame, outcomes: pd.DataFrame, cap_frames: int = NO_THROW_CAP_FRAMES) -> pd.DataFrame:
    """Choose the frame at which route-runner depth is measured for each dropback.

    ``ball`` holds the football's SNAP and AFTER_SNAP tracking rows (``gameId``, ``playId``, ``frameId``,
    ``frameType``, ``playDirection``, ``x``, ``event``). ``outcomes`` maps each play to ``throw``, ``sack`` or
    ``scramble``. A throw uses the first frame from release to arrival with the ball at or past the line of
    scrimmage, or the arrival frame if the ball never crosses in flight. A sack or scramble uses the earlier of its
    event (the tracking ``run`` event marks a scramble start) and ``cap_frames`` after the snap. Plays missing the
    needed events are absent from the result.
    """
    snaps = ball.loc[ball.frameType.eq("SNAP") & ball.playDirection.isin(["left", "right"])]
    snaps = snaps[KEYS + ["frameId", "x", "playDirection"]].rename(columns={"frameId": "snap", "x": "line"})
    snaps["sign"] = np.where(snaps.pop("playDirection").eq("right"), 1, -1)
    snaps = snaps.merge(outcomes[KEYS + ["outcome"]], on=KEYS, validate="1:1")
    frames = ball[KEYS + ["frameId", "x", "event"]].merge(snaps, on=KEYS, validate="m:1")
    frames = frames.loc[frames.frameId.ge(frames.snap)]

    def first(mask: pd.Series, name: str) -> pd.Series:
        return frames.loc[mask].groupby(KEYS).frameId.min().rename(name)

    out = snaps.join(first(frames.event.isin(RELEASE), "release"), on=KEYS).join(
        first(frames.event.isin(ARRIVAL), "arrival"), on=KEYS,
    )
    for outcome, events in NO_THROW_EVENTS.items():
        out = out.join(first(frames.outcome.eq(outcome) & frames.event.isin(events), outcome), on=KEYS)
    flight = frames.merge(out[KEYS + ["release", "arrival"]], on=KEYS, validate="m:1")
    crossed = flight.loc[
        flight.frameId.ge(flight.release) & flight.frameId.le(flight.arrival)
        & (flight.sign * (flight.x - flight.line)).ge(0),
    ].groupby(KEYS).frameId.min().rename("crossing")
    out = out.join(crossed, on=KEYS)

    throw = out.outcome.eq("throw") & out.release.notna() & out.arrival.notna()
    event = out.sack.fillna(out.scramble)
    no_throw = out.outcome.isin(list(NO_THROW_EVENTS)) & event.notna()
    cap = out.snap + cap_frames
    out["frame"] = np.select(
        [throw & out.crossing.notna(), throw, no_throw], [out.crossing, out.arrival, np.minimum(event, cap)], np.nan,
    )
    out["source"] = np.select(
        [throw & out.crossing.notna(), throw, no_throw & event.lt(cap), no_throw],
        ["ball_crossing", "arrival_behind_line", "event_before_cap", "cap"], "missing",
    )
    out = out.loc[out.source.ne("missing")].astype({"frame": "int64"})
    return out[KEYS + ["outcome", "snap", "line", "sign", "frame", "source"]].reset_index(drop=True)


def route_runner_depths(players: pd.DataFrame, time_points: pd.DataFrame) -> pd.DataFrame:
    """Mean and max downfield depth past the line of route runners at each play's time point.

    ``players`` holds tracking rows (``gameId``, ``playId``, ``nflId``, ``frameId``, ``x``) for the offensive
    players treated as route runners.
    """
    at = players[KEYS + ["nflId", "frameId", "x"]].merge(
        time_points[KEYS + ["frame", "line", "sign"]], left_on=KEYS + ["frameId"], right_on=KEYS + ["frame"],
        validate="m:1",
    )
    at["depth"] = at.sign * (at.x - at.line)
    stats = at.groupby(KEYS).agg(runners=("nflId", "nunique"), mean_depth=("depth", "mean"), max_depth=("depth", "max"))
    return time_points.merge(stats.reset_index(), on=KEYS, how="left", validate="1:1").fillna({"runners": 0})


def label_offensive_action(
    family: Literal["run", "dropback"],
    *,
    run_location: str | None = None,
    screen_charted: bool = False,
    run_pass_option: bool = False,
    mean_depth: float | None = None,
    threshold: float = LONG_DEPTH_YARDS,
) -> TrackedLabel:
    """Use the run family, FTN screens or tracked route-runner depth to label an action.

    Conditional (RPO) calls stay unknown. A dropback without a measured mean depth stays unknown.
    """
    if family == "run":
        direction = charted_run_direction(run_location)
        if run_pass_option:
            return TrackedLabel(None, "conditional_call", direction)
        evidence = "charted_run_location" if direction else "missing_run_location"
        return TrackedLabel("run", evidence, direction)
    if run_pass_option:
        return TrackedLabel(None, "conditional_call")
    if family != "dropback":
        raise ValueError(f"Unsupported offensive family: {family!r}")
    if screen_charted:
        return TrackedLabel("screen", "ftn_screen")
    if mean_depth is None or np.isnan(mean_depth):
        return TrackedLabel(None, "missing_tracked_depth")
    if mean_depth >= threshold:
        return TrackedLabel("long_pass", "tracked_depth")
    return TrackedLabel("short_pass", "tracked_depth")
