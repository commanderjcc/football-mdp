"""Count initial rushers from BDB player tracking on any snap, including designed runs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from football_transition.mdp_optimized.defensive_actions.bdb_ngs_chart_rules import (
    PLAY_KEY,
    assign_actions,
)

WINDOW_FRAMES = 10  # 1.0 s after the snap at BDB's 10 Hz
OFFENSIVE_LINE = frozenset({"C", "G", "T"})
FIELD_LENGTH = 120.0
EXTRA_RUSHERS = 5


def defender_gaps(
    tracking: pd.DataFrame, plays: pd.DataFrame, linemen: set, *, window: int = WINDOW_FRAMES,
) -> pd.DataFrame:
    """Per defender, the closest approach to the line and to an offensive lineman after the snap.

    The LOS gap is yards on the defense's side of the ball's snap position (negative is past
    it). The lineman gap is the distance to the nearest tracked offensive C, G or T.
    """
    snap = tracking.loc[tracking.frameType.eq("SNAP")].groupby(PLAY_KEY).frameId.min().rename("snap")
    frames = tracking.merge(snap.reset_index(), on=PLAY_KEY)
    frames["k"] = frames.frameId - frames.snap
    frames = frames.loc[frames.k.between(0, window)]
    frames = frames.merge(plays[[*PLAY_KEY, "defensiveTeam", "possessionTeam"]], on=PLAY_KEY)
    frames["x"] = np.where(frames.playDirection.eq("left"), FIELD_LENGTH - frames.x, frames.x)

    ball = frames.loc[frames.club.eq("football") & frames.k.eq(0), [*PLAY_KEY, "x"]]
    if ball.duplicated(PLAY_KEY).any():
        raise ValueError("More than one ball row at the snap")
    defense = frames.loc[frames.club.eq(frames.defensiveTeam), [*PLAY_KEY, "nflId", "k", "x", "y"]]
    if defense.duplicated([*PLAY_KEY, "nflId", "k"]).any():
        raise ValueError("Duplicate defender frame")
    line = frames.loc[
        frames.club.eq(frames.possessionTeam) & frames.nflId.isin(linemen), [*PLAY_KEY, "k", "x", "y"]
    ]

    defense = defense.merge(ball.rename(columns={"x": "los"}), on=PLAY_KEY)
    defense["los_gap"] = defense.x - defense.los
    pairs = defense.merge(line, on=[*PLAY_KEY, "k"], suffixes=("", "_ol"))
    pairs["ol_distance"] = np.hypot(pairs.x - pairs.x_ol, pairs.y - pairs.y_ol)
    nearest = pairs.groupby([*PLAY_KEY, "nflId", "k"]).ol_distance.min().rename("nearest_ol")
    defense = defense.merge(nearest.reset_index(), on=[*PLAY_KEY, "nflId", "k"], how="left")

    gaps = defense.groupby([*PLAY_KEY, "nflId"]).agg(
        frames=("k", "nunique"), lineman_frames=("nearest_ol", "count"),
        los_gap=("los_gap", "min"), ol_gap=("nearest_ol", "min"),
    ).reset_index()
    gaps["complete"] = gaps.frames.eq(window + 1) & gaps.lineman_frames.eq(window + 1)
    return gaps


def is_rusher(gaps: pd.DataFrame, los_yards: float, lineman_yards: float) -> pd.Series:
    """A defender reaches the line, or engages an offensive lineman, within the window."""
    return gaps.los_gap.le(los_yards) | gaps.ol_gap.le(lineman_yards)


def rush_counts(gaps: pd.DataFrame, los_yards: float, lineman_yards: float) -> pd.DataFrame:
    """Count tracking rushers per play; unknown unless all 11 defenders have the full window."""
    counted = gaps.assign(
        rusher=is_rusher(gaps, los_yards, lineman_yards) & gaps.complete,
    ).groupby(PLAY_KEY).agg(
        tracking_defenders=("nflId", "size"), tracking_complete=("complete", "sum"),
        rushers=("rusher", "sum"),
    ).reset_index()
    known = counted.tracking_defenders.eq(11) & counted.tracking_complete.eq(11)
    counted["tracking_rushers"] = counted.rushers.where(known).astype("Int64")
    return counted.drop(columns="rushers")


def settle_with_tracking(evidence: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Fill unknown dropback extra-rusher decisions with the tracking count."""
    settled = evidence.merge(counts, on=PLAY_KEY, how="left", validate="one_to_one")
    settled["chart_defensive_action"] = settled.defensive_action
    settled["tracking_extra_rushers"] = settled.tracking_rushers.astype("Int64").ge(EXTRA_RUSHERS)
    # BDB flags decide whenever they can; tracking only fills the unknowns.
    settled["extra_rushers"] = settled.bdb_extra_rushers.astype("boolean").fillna(
        settled.tracking_extra_rushers
    )
    if "stratum" in settled:
        runs = settled.stratum.eq("run").fillna(False)
        settled.loc[runs, ["tracking_extra_rushers", "extra_rushers"]] = pd.NA
    return assign_actions(settled, settled.extra_rushers)
