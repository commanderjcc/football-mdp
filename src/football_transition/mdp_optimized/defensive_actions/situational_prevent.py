"""Retrospective Prevent screening from the game situation and defensive alignment."""

from __future__ import annotations

import pandas as pd

from football_transition.core.presnap import defense_count
from football_transition.mdp_optimized.defensive_actions.bdb_ngs_chart_rules import PLAY_KEY

SAFETY_POSITIONS = {"S", "FS", "SS", "SAF"}
PREVENT_WINDOW_SECONDS = 120
PREVENT_SAFETY_DEPTH = 15
PREVENT_MAX_LEAD: int | None = None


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
        valid=depth.between(-120, 120), on_line=depth.abs().le(2),
        deep_safety=depth.ge(15) & safety, deep_safety_20=depth.ge(20) & safety,
    )
    counts = defenders.groupby(PLAY_KEY).agg(
        players=("nflId", "size"), unique=("nflId", "nunique"), valid=("valid", "sum"),
        on_line=("on_line", "sum"), deep_safeties=("deep_safety", "sum"),
        deep_safeties_20=("deep_safety_20", "sum"),
    )
    complete = counts[["players", "unique", "valid"]].eq(11).all(axis=1)
    return counts.loc[complete, ["on_line", "deep_safeties", "deep_safeties_20"]].astype("Int64").reset_index()


def _count(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    return values.where(values.between(1, 11) & values.eq(values.round())).astype("Int64")


def legacy_detect_prevent(plays: pd.DataFrame) -> pd.Series:
    """Apply the original light-box rule when all three inputs are available."""
    known = plays[["bdb_initial_rushers", "ngs_box", "ngs_db"]].notna().all(axis=1)
    called = plays.bdb_initial_rushers.le(3) & plays.ngs_box.le(4) & plays.ngs_db.ge(6)
    return called.astype("boolean").where(known).rename("prevent")


def prevent_situation(
    plays: pd.DataFrame, *, q2_seconds: int = PREVENT_WINDOW_SECONDS, q4_seconds: int = PREVENT_WINDOW_SECONDS,
    max_lead: int | None = PREVENT_MAX_LEAD,
) -> pd.Series:
    quarter = plays.qtr.astype("Int64")
    clock = plays.half_seconds_remaining.astype("Float64")
    score = plays.score_differential.astype("Float64")  # offense minus defense
    distance = plays.yardline_100.astype("Float64")
    late_half = quarter.eq(2) & clock.between(0, q2_seconds) & distance.ge(35)
    protects_lead = score.lt(0) if max_lead is None else score.between(-max_lead, -1)
    late_game = quarter.eq(4) & clock.between(0, q4_seconds) & protects_lead & distance.ge(25)
    return (late_half | late_game).where(distance.between(1, 99))


def screen_inputs(plays: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    box = _count(plays.defenders_in_box)
    personnel = {v: defense_count(v) for v in plays.defense_personnel.dropna().unique()}
    db = plays.defense_personnel.map(personnel).astype("Int64")
    rushers = _count(plays.number_of_pass_rushers)
    if "n_pass_rushers" in plays:
        rushers = rushers.fillna(_count(plays.n_pass_rushers))
    return box, db, rushers


def tracking_alignment(
    plays: pd.DataFrame, box: pd.Series, db: pd.Series, portable: pd.Series, *, revised: bool,
    safety_depth: int = 15,
) -> pd.Series:
    safety_column = {15: "deep_safeties", 20: "deep_safeties_20"}[safety_depth]
    if not {"on_line", safety_column}.issubset(plays.columns):
        return portable
    on_line = plays.on_line.astype("Int64")
    deep_safeties = plays[safety_column].astype("Int64")
    tracking = on_line.le(4) & (box.le(5) | box.isna()) & (
        (db.ge(6) & box.le(4)) | (deep_safeties.ge(2) & (db.ge(6) | box.le(5)))
    )
    if revised and "bdb_initial_rushers" in plays:
        tracking &= _count(plays.bdb_initial_rushers).le(4).fillna(True)
    return tracking.where(on_line.notna() & deep_safeties.notna(), portable)


def legacy_screen_prevent(plays: pd.DataFrame, *, use_tracking: bool = False) -> pd.Series:
    """Reproduce the original portable and tracking-assisted screens."""
    box, db, rushers = screen_inputs(plays)
    few = rushers.le(4)
    portable = db.ge(6) & (box.le(4) | (box.le(5) & few)) & few.fillna(True)
    alignment = tracking_alignment(plays, box, db, portable, revised=False) if use_tracking else portable
    return (prevent_situation(plays, q2_seconds=90, q4_seconds=120, max_lead=None) & alignment).rename("prevent")


def screen_prevent(
    plays: pd.DataFrame, *, use_tracking: bool = False, window_seconds: int = PREVENT_WINDOW_SECONDS,
    safety_depth: int = PREVENT_SAFETY_DEPTH, max_lead: int | None = PREVENT_MAX_LEAD,
) -> pd.Series:
    """Label clean ordinary snaps from situation and alignment with nullable evidence."""
    box, db, rushers = screen_inputs(plays)
    portable = (db.ge(7) | (db.ge(6) & box.le(4))) & rushers.le(4).fillna(True)
    alignment = (
        tracking_alignment(plays, box, db, portable, revised=True, safety_depth=safety_depth)
        if use_tracking else portable
    )
    situation = prevent_situation(plays, q2_seconds=window_seconds, q4_seconds=window_seconds, max_lead=max_lead)
    return (situation & alignment).rename("prevent")


def detect_prevent(plays: pd.DataFrame) -> pd.Series:
    """Use the revised tracking rule when aligned and the revised portable rule elsewhere."""
    return screen_prevent(plays, use_tracking=True)
