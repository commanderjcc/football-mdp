"""One row per clean run or dropback, with rules targets and reduced call weights."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from football_transition.core.live_time import MAX_LIVE_SECONDS, live_time_labels
from football_transition.core.rules import GameState, TransitionOutcome, apply_outcome
from football_transition.mdp_optimized.field_position.chronological_endpoints import ordinary_play_outcomes

KEY = ["game_id", "play_id"]
OFFENSE = ("run", "screen", "short", "deep")
DEFENSE = ("prevent", "aggressive", "balanced_man", "balanced_zone")
OFFENSE_WEIGHTS = [f"p_{action}" for action in OFFENSE]
DEFENSE_WEIGHTS = [f"p_{action}" for action in DEFENSE]
FIELD_BANDS = (0, 5, 10, 20, 50, 80, 95, 99)
BASE_KERNEL_FEATURES = ("offense_call", "defense_call", "yardline_100")

STATE_COLUMNS = {
    "ydstogo": "distance", "qtr": "quarter", "posteam": "possession", "defteam": "defense_team",
}
NEXT_COLUMNS = (
    "next_possession", "next_defense_team", "next_yardline_100", "next_down", "next_distance",
    "next_posteam_score", "next_defteam_score", "next_score_differential", "next_quarter",
    "next_quarter_seconds_remaining", "next_half_seconds_remaining", "next_game_seconds_remaining",
    "next_phase", "next_resume_phase", "next_clock_restart", "next_posteam_timeouts_remaining",
    "next_defteam_timeouts_remaining",
)


def _next_state(row) -> tuple:
    if pd.isna(row.quarter) or row.quarter not in (1, 2, 3, 4):
        return ("unsupported_period",) + (None,) * len(NEXT_COLUMNS)
    if row.endpoint_status != "known":
        return (row.endpoint_status,) + (None,) * len(NEXT_COLUMNS)
    clock = row.quarter_seconds_remaining
    if pd.isna(clock) or clock == 0:
        status = "untimed_down" if clock == 0 else "invalid_snap_state"
        return (status,) + (None,) * len(NEXT_COLUMNS)
    scores = (row.posteam_score, row.defteam_score)
    if (any(pd.isna(value) or value < 0 for value in scores)
            or pd.isna(row.down) or row.down not in (1, 2, 3, 4)
            or pd.isna(row.distance) or row.distance <= 0 or not 0 < clock <= 900):
        return ("invalid_snap_state",) + (None,) * len(NEXT_COLUMNS)
    state = GameState(
        offense=row.possession, defense=row.defense_team, yardline_100=row.yardline_100,
        down=int(row.down), yards_to_go=row.distance, offense_score=int(scores[0]),
        defense_score=int(scores[1]), quarter=int(row.quarter), seconds_remaining=clock,
    )
    elapsed = row.game_clock_seconds
    timed = pd.notna(elapsed)
    if row.event == "incomplete" and row.gain != 0:
        return ("invalid_incomplete_gain",) + (None,) * len(NEXT_COLUMNS)
    outcome = TransitionOutcome(row.event, row.gain, row.out_of_bounds == 1)
    next_state = apply_outcome(state, row.action, outcome, elapsed_seconds=elapsed if timed else 0.0)
    flipped = next_state.offense != row.possession
    timeouts = (row.posteam_timeouts_remaining, row.defteam_timeouts_remaining)
    phase = next_state.phase
    restart = row.clock_restart if phase == "scrimmage" else next_state.clock_restart
    # Without a duration near expiry, whether to enter period_end is unknown.
    if not timed and clock <= MAX_LIVE_SECONDS and phase != "try":
        phase = None
    return (
        "complete" if timed else "missing_live_time",
        next_state.offense, next_state.defense, next_state.yardline_100, next_state.down,
        next_state.yards_to_go, next_state.offense_score, next_state.defense_score,
        next_state.offense_score - next_state.defense_score, next_state.quarter,
        next_state.seconds_remaining if timed else None,
        next_state.seconds_remaining + 900 * (row.quarter % 2) if timed else None,
        next_state.seconds_remaining + 900 * (4 - row.quarter) if timed else None,
        phase, next_state.resume_phase, restart, *(timeouts[::-1] if flipped else timeouts),
    )


def transition_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Compute adjacency and clock labels before dropping any non-cohort records."""
    cohort, _ = ordinary_play_outcomes(raw)
    snap = raw.iloc[cohort.source_row.to_numpy()].reset_index(drop=True)
    keep = ~snap.aborted_play.eq(1) & ~snap.play_type_nfl.isin(["NO_PLAY", "FREE_KICK"])
    cohort, snap = cohort.loc[keep].copy(), snap.loc[keep]
    context = [
        "week", "game_date", "season_type", "down", "ydstogo", "qtr", "quarter_seconds_remaining",
        "half_seconds_remaining", "game_seconds_remaining", "score_differential", "posteam_score",
        "defteam_score", "posteam_timeouts_remaining", "defteam_timeouts_remaining",
        "yards_gained", "complete_pass", "out_of_bounds", "fourth_down_failed",
    ]
    rows = cohort.join(snap[context]).rename(columns={**STATE_COLUMNS, "game_date": "date"})
    rows["date"] = pd.to_datetime(rows.date, format="%Y-%m-%d")
    rows["split"] = rows.season.map({
        2021: "train", 2022: "train", 2023: "train", 2024: "validation", 2025: "test",
    })
    clocks = live_time_labels(raw.assign(end_clock_time=raw.get("end_clock_time")))
    rows = rows.merge(clocks[KEY + [
        "live_seconds", "game_clock_seconds", "live_label_status", "clock_restart",
        "clock_running_at_dead", "timeout_before",
    ]], on=KEY, validate="one_to_one", how="left")
    # The broad normal rule branches identically across these play mechanisms.
    rows["outcome"] = rows.event.mask(rows.event.eq("normal"), np.select(
        [rows.is_scramble, rows.action.eq("run"), rows.complete_pass.eq(1)],
        ["scramble", "run", "complete"], default="other_dropback",
    ))
    rows["score"] = rows.event.isin(["offense_td", "defense_td", "safety"])
    next_rows = pd.DataFrame.from_records(
        (_next_state(row) for row in rows.itertuples(index=False)),
        columns=("next_state_status", *NEXT_COLUMNS), index=rows.index,
    )
    rows = rows.join(next_rows)
    rows["turnover"] = rows.is_interception | rows.is_fumble_lost | rows.fourth_down_failed.eq(1)
    rows["possession_switched"] = rows.next_possession.ne(rows.possession).where(rows.next_possession.notna())
    rows["field_band"] = pd.cut(rows.yardline_100, FIELD_BANDS, labels=False)
    rows["label_ctx_prevent_quarter"] = rows.quarter
    rows["label_ctx_prevent_half_seconds"] = rows.half_seconds_remaining
    rows["label_ctx_prevent_score_difference"] = rows.score_differential
    # The per-game row order is already supplied by ordinary_play_outcomes / order_plays.
    return rows.sort_values(["date", "game_id"], kind="stable").reset_index(drop=True)


def validate_weights(frame: pd.DataFrame) -> None:
    for columns in (OFFENSE_WEIGHTS, DEFENSE_WEIGHTS):
        weights = frame[columns].to_numpy(dtype=float, na_value=np.nan)
        if (not np.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any()
                or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-12)):
            raise ValueError(f"Expected finite, normalized call weights for {columns}")


def expand_weighted(df: pd.DataFrame) -> pd.DataFrame:
    """Expand each snap into all 16 action pairs in stable order, including zero mass."""
    validate_weights(df)
    pairs = list(product(OFFENSE, DEFENSE))
    rows = df.iloc[np.repeat(np.arange(len(df)), len(pairs))].reset_index(drop=True)
    offense, defense = np.array(pairs).T
    rows["offense_call"] = pd.Categorical(np.tile(offense, len(df)), categories=OFFENSE)
    rows["defense_call"] = pd.Categorical(np.tile(defense, len(df)), categories=DEFENSE)
    off_weights = df[OFFENSE_WEIGHTS].to_numpy(dtype=float)
    def_weights = df[DEFENSE_WEIGHTS].to_numpy(dtype=float)
    rows["weight"] = (off_weights[:, :, None] * def_weights[:, None, :]).ravel()
    return rows
