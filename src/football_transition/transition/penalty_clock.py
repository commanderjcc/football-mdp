"""Penalty restart rules and the 2022–23 dead-ball timing labels."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.core.chronology import order_plays
from football_transition.core.live_time import (
    MAX_LIVE_SECONDS,
    POSSIBLE_PRE_SNAP_FOULS,
    PRE_SNAP_FOULS,
    live_time_labels,
)
from football_transition.core.rules import ClockContext, GameState
from football_transition.penalty.labels import EXCLUDED_FLAGS, EXCLUDED_NARRATIVE, FLAG, PENALTY
from football_transition.penalty.rules import LiveFoul, PresnapFoul

PLAY_CLOCK_LIMITS = {
    "accepted_presnap": 25.0, "accepted_live": 25.0,  # enforcement (Rule 4-6-2)
    "declined_live": 40.0,  # no enforcement reset
    "late_defensive_presnap": 40.0,  # defensive foul that stops the clock (Rule 4-7-1)
}
MIN_TEMPO_ROWS = 30


def after_foul(before: GameState, resolved: GameState, clean: GameState | None,
               foul: PresnapFoul | LiveFoul) -> GameState:
    """Set the restart after Rule 4 foul administration without spending game time."""
    if resolved.phase != "scrimmage" or resolved.offense != before.offense:
        return resolved
    quarter, dead = resolved.quarter, resolved.seconds_remaining
    running = before.clock_context == "running_at_snap"
    if (isinstance(foul, PresnapFoul) and running and foul.side == "defense"
            and quarter in {2, 4} and dead <= 120):
        # Rule 4-7-1 Item 2 defaults to ready. The existing clock decision can
        # still charge a timeout. The offense's restart election is not modelled.
        return replace(resolved, clock_restart="ready", clock_context="late_defensive_presnap")
    if (quarter == 2 and dead <= 120) or (quarter == 4 and dead <= 300):
        return replace(resolved, clock_restart="snap")
    kind: ClockContext
    if isinstance(foul, PresnapFoul):
        # A whistle at the attempted snap inherits the clock status just before
        # the whistle. In Q4 an offensive pre-snap foul stops it until the snap.
        if not running or (quarter == 4 and foul.side == "offense"):
            return resolved
        kind = "accepted_presnap"
    else:
        if clean is None or clean.clock_restart == "snap":
            return replace(resolved, clock_restart="snap")
        kind = "declined_live" if resolved is clean else "accepted_live"
    return replace(resolved, clock_restart="ready", clock_context=kind)


def _penalty_intervals(raw: pd.DataFrame) -> pd.DataFrame:
    """An isolated flag immediately followed by a clean same-team, same-quarter snap."""
    plays, _ = order_plays(raw)
    labels = live_time_labels(raw)
    desc = plays.desc.fillna("")
    flagged = plays.penalty.eq(1) | plays.penalty_type.notna() | desc.str.contains(FLAG)
    offsetting = desc.str.contains(r"\boffsetting\b", case=False)
    declined = desc.str.contains(r"\bdeclined\b", case=False)
    multiple = desc.str.count(PENALTY).gt(1)
    prefix = desc.str.split(r"(?i)\bpenalty on\b", n=1).str[0]
    live = plays.play_type.isin(["run", "pass"]) | labels.nullified_snap
    presnap = plays.play_type.eq("no_play") & ~live & desc.str.contains(
        rf"\b(?:{PRE_SNAP_FOULS}|{POSSIBLE_PRE_SNAP_FOULS})\b", case=False, regex=True,
    )
    quarter = plays.qtr
    remaining = plays.quarter_seconds_remaining
    next_clock = remaining.shift(-1)
    live_seconds = labels.timestamp_seconds
    start = pd.to_datetime(plays.time_of_day, utc=True, errors="coerce", format="ISO8601")
    end = pd.to_datetime(plays.end_clock_time, utc=True, errors="coerce", format="ISO8601")
    # Pre-snap whistles have no live duration or whistle-end timestamp. Use
    # their row clock and time_of_day as the dead-ball observations.
    dead = remaining - live_seconds.where(live, 0)
    wall = (start.shift(-1) - end.where(live, start)).dt.total_seconds()
    runoff = dead - next_clock
    next_snap = (plays.play_type.shift(-1).isin(["run", "pass", "punt", "field_goal", "qb_kneel", "qb_spike"])
                 & plays.down.shift(-1).isin([1, 2, 3, 4]) & ~plays.two_point_attempt.shift(-1).eq(1))
    same_game = plays.game_id.eq(plays.game_id.shift(-1))
    same_quarter = quarter.eq(quarter.shift(-1))
    same_team = plays.posteam.eq(plays.posteam.shift(-1))
    stopped = plays[["incomplete_pass", "interception", "fumble_lost", "touchdown", "safety",
                     "fourth_down_failed"]].eq(1).any(axis=1)
    stopped |= prefix.str.contains(r"\b(?:pass incomplete|intercepted|touchdown|safety)\b", case=False)
    recovery = prefix.str.extract(r"(?i)\brecovered by ([A-Z]{2,3})(?=-)", expand=False)
    stopped |= recovery.notna() & recovery.ne(plays.posteam)
    # On an erased fourth down the underlying result is often absent.
    stopped |= plays.play_type.eq("no_play") & plays.down.eq(4)
    prior_running = (plays.game_id.eq(plays.game_id.shift(1)) & quarter.eq(quarter.shift(1))
                     & labels.clock_restart.shift(1).isin(["running", "ready"]))
    # When the gap reached the warning before the whistle, the prior play's
    # restart label no longer describes the clock at the whistle.
    prior_warning = quarter.isin([2, 4]) & dead.eq(120) & dead.shift(1).gt(120)
    prior_running &= ~prior_warning
    protected = (quarter.eq(2) & dead.le(120)) | (quarter.eq(4) & dead.le(300))
    q4_offense_whistle = presnap & quarter.eq(4) & plays.penalty_team.eq(plays.posteam)
    late_defense = (presnap & prior_running & plays.penalty_team.eq(plays.defteam)
                    & quarter.isin([2, 4]) & dead.le(120) & ~declined & ~offsetting)
    ready = ((live & ~stopped) | (presnap & prior_running)) & ~protected & ~q4_offense_whistle
    warning = quarter.isin([2, 4]) & dead.gt(120) & next_clock.eq(120)
    excluded = plays[list(EXCLUDED_FLAGS)].eq(1).any(axis=1) | plays.timeout.eq(1) | plays.replay_or_challenge.eq(1)
    excluded |= desc.str.contains(r"10[ -]second runoff", case=False)
    keep = (flagged & (live | presnap) & (~multiple | offsetting) & ~prefix.str.contains(EXCLUDED_NARRATIVE)
            & ~excluded & quarter.between(1, 4) & same_game & same_quarter & same_team & next_snap
            & ~flagged.shift(-1, fill_value=False) & wall.gt(0) & runoff.ge(-2) & next_clock.gt(0)
            & (~live | live_seconds.between(0, MAX_LIVE_SECONDS, inclusive="right")))
    return pd.DataFrame({
        "kind": np.select([offsetting, declined], ["offsetting", "declined"], default="accepted"),
        "stage": np.where(live, "live", "presnap"), "wall": wall, "runoff": runoff.clip(lower=0),
        "ready": ready, "late_defense": late_defense, "warning": warning,
        "no_huddle": plays.no_huddle.shift(-1).eq(1),
    }).loc[keep]


def fit_penalty_timing(raw_root: Path, seasons: tuple[int, ...], levels: np.ndarray) -> dict:
    """Measure wall and game time by flag outcome and fit the ready-for-play runoff."""
    intervals = pd.concat([
        _penalty_intervals(pd.read_parquet(raw_root / f"play_by_play_{season}.parquet")) for season in seasons
    ])
    measured = {}
    ready_runoff = {}
    for (kind, stage), rows in intervals.groupby(["kind", "stage"]):
        key = f"{kind}_{stage}"
        measured[key] = {
            "n": len(rows), "median_dead_ball_to_snap_wall_seconds": round(float(rows.wall.median()), 2),
            "mean_runoff_seconds": round(float(rows.runoff.mean()), 2),
        }
        if key in PLAY_CLOCK_LIMITS:
            ready = rows[rows.ready & ~rows.warning]
            measured[key]["ready_fit_n"] = _fit_ready(ready, key, levels, ready_runoff)
    late_defense = intervals[intervals.late_defense]
    measured["late_defensive_presnap"] = {
        "ready_fit_n": _fit_ready(late_defense, "late_defensive_presnap", levels, ready_runoff),
    }
    return {"measured": measured, "ready_runoff": ready_runoff}


def _fit_ready(rows: pd.DataFrame, key: str, levels: np.ndarray, tables: dict) -> int:
    limit = PLAY_CLOCK_LIMITS[key]
    # Allow two seconds for the whole-second game clock and timestamp-proxy error.
    fit = rows[rows.runoff.le(limit + 2)]
    if len(fit) >= MIN_TEMPO_ROWS:
        runoff = fit.runoff.clip(upper=limit)
        tables[key] = np.quantile(runoff, levels).round(2).tolist()
        tempo = np.select([runoff.ge(limit - 3), fit.no_huddle], ["drain", "hurry"], default="normal")
        for choice in ("hurry", "normal", "drain"):
            cell = runoff[tempo == choice]
            if len(cell) >= MIN_TEMPO_ROWS:
                tables[f"{key}|{choice}"] = np.quantile(cell, levels).round(2).tolist()
    return len(fit)
