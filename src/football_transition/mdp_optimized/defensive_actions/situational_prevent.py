"""Retrospective Prevent screening from the game situation and defensive alignment."""

from __future__ import annotations

import pandas as pd

from football_transition.core.presnap import defense_count
from football_transition.mdp_optimized.defensive_actions.bdb_ngs_chart_rules import PLAY_KEY

SAFETY_POSITIONS = {"S", "FS", "SS", "SAF"}


def snap_alignment(snaps: pd.DataFrame, plays: pd.DataFrame, positions: pd.Series) -> pd.DataFrame:
    """Count defenders within 2 yd of the ball and measure the deepest two safeties."""
    ball = snaps.loc[snaps.club.eq("football"), [*PLAY_KEY, "x", "playDirection"]]
    ball = ball.loc[~ball.duplicated(PLAY_KEY, keep=False) & ball.playDirection.isin(["left", "right"])]
    ball = ball.rename(columns={"x": "ball_x"})
    defenders = snaps.merge(plays[[*PLAY_KEY, "defensiveTeam"]], on=PLAY_KEY, validate="many_to_one")
    defenders = defenders.loc[defenders.club.eq(defenders.defensiveTeam)].drop(columns="playDirection")
    defenders = defenders.merge(ball, on=PLAY_KEY, validate="many_to_one")
    depth = (defenders.x - defenders.ball_x) * defenders.playDirection.map({"left": -1, "right": 1})
    safety = defenders.nflId.map(positions).isin(SAFETY_POSITIONS)
    defenders = defenders.assign(
        valid=depth.between(-120, 120), on_line=depth.abs().le(2), deep_safety=depth.ge(15) & safety,
    )
    counts = defenders.groupby(PLAY_KEY).agg(
        players=("nflId", "size"), unique=("nflId", "nunique"), valid=("valid", "sum"),
        on_line=("on_line", "sum"), deep_safeties=("deep_safety", "sum"),
    )
    complete = counts[["players", "unique", "valid"]].eq(11).all(axis=1)
    return counts.loc[complete, ["on_line", "deep_safeties"]].astype("Int64").reset_index()


def _count(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    return values.where(values.between(1, 11) & values.eq(values.round())).astype("Int64")


def detect_prevent(plays: pd.DataFrame) -> pd.Series:
    """Apply the default light-box rule when all three inputs are available."""
    known = plays[["bdb_initial_rushers", "ngs_box", "ngs_db"]].notna().all(axis=1)
    called = plays.bdb_initial_rushers.le(3) & plays.ngs_box.le(4) & plays.ngs_db.ge(6)
    return called.astype("boolean").where(known).rename("prevent")


def screen_prevent(plays: pd.DataFrame, *, use_tracking: bool = False) -> pd.Series:
    """Return a nullable screen; missing alignment can leave a plausible snap unresolved.

    The caller supplies clean ordinary snaps and optional FTN/NGS rush counts.
    The charted coverage and the play result never enter this rule.
    """
    quarter = plays.qtr.astype("Int64")
    clock = plays.half_seconds_remaining.astype("Float64")
    score = plays.score_differential.astype("Float64")  # offense minus defense
    distance = plays.yardline_100.astype("Float64")
    late_half = quarter.eq(2) & clock.between(0, 90) & distance.ge(35)
    late_game = quarter.eq(4) & clock.between(0, 120) & score.lt(0) & distance.ge(25)
    situation = (late_half | late_game).where(distance.between(1, 99))

    box = _count(plays.defenders_in_box)
    personnel = {v: defense_count(v) for v in plays.defense_personnel.dropna().unique()}
    db = plays.defense_personnel.map(personnel).astype("Int64")
    rushers = _count(plays.number_of_pass_rushers).fillna(_count(plays.n_pass_rushers))
    # A very light box with dime personnel can decide even when no rush count is available.
    # An observed 5+ is contrary evidence on the portable tier.
    few = rushers.le(4)
    portable = db.ge(6) & (box.le(4) | (box.le(5) & few)) & few.fillna(True)
    if not use_tracking:
        return (situation & portable).rename("prevent")

    on_line = plays.on_line.astype("Int64")
    deep_safeties = plays.deep_safeties.astype("Int64")
    tracking = on_line.le(4) & (box.le(5) | box.isna()) & (
        (db.ge(6) & box.le(4)) | (deep_safeties.ge(2) & (db.ge(6) | box.le(5)))
    )
    alignment = tracking.where(on_line.notna() & deep_safeties.notna(), portable)
    return (situation & alignment).rename("prevent")
