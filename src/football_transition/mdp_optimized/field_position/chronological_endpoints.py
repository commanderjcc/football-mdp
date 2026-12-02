"""Offense-relative field position and physical targets for ordinary NFL plays."""

from __future__ import annotations

import numpy as np
import pandas as pd

from football_transition.explainable.data import ACTION_EVENTS, RAW_COLUMNS, gain_bin, prepare_frame
from football_transition.predictive.chronology import order_plays

ORDINARY_ACTIONS = ("run", "dropback")
KICK_FLAGS = ("punt_attempt", "field_goal_attempt", "kickoff_attempt", "extra_point_attempt")
KICK_TYPES = ("punt", "field_goal", "kickoff", "extra_point")
KICK_CODES = ("PUNT", "FIELD_GOAL", "KICK_OFF", "XP_KICK")
REQUIRED_COLUMNS = (
    "season", "game_id", "play_id", "play_type", "play_type_nfl", "posteam", "defteam",
    "yardline_100", "yards_gained", "qb_dropback", "qb_scramble", "qb_kneel", "qb_spike",
    "two_point_attempt", *KICK_FLAGS, "play_deleted", "penalty", "touchdown", "td_team", "safety",
    "interception", "fumble_lost", "fumbled_2_team", "sack", "incomplete_pass",
)
PBP_COLUMNS = tuple(dict.fromkeys((*REQUIRED_COLUMNS, *RAW_COLUMNS, "yrdln")))


def ordinary_play_outcomes(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Adapt complete nflverse game records before filtering to the ordinary-play cohort.

    yardline_100 and end_yardline_100 both measure distance to the original
    offense's target goal line. Positive gain moves toward that goal line.
    action is an observed broad family (including scrambles in dropback).
    Unknown events or spots remain in the cohort with a null joint target.
    """
    missing = set(REQUIRED_COLUMNS).difference(raw.columns)
    if missing:
        raise ValueError(f"Missing ordinary-play source columns: {sorted(missing)}")

    source = raw.assign(_original_row=np.arange(len(raw)))
    p, chronology = order_plays(source)
    deleted = p.play_deleted.eq(1)
    nullified = p.play_type.eq("no_play") | p.play_type_nfl.eq("PENALTY")
    flagged_penalty = p.penalty.eq(1)
    kicks = (p.play_type.isin(KICK_TYPES) | p.play_type_nfl.isin(KICK_CODES)
             | p[list(KICK_FLAGS)].eq(1).any(axis=1))
    tries = p.two_point_attempt.eq(1) | p.play_type_nfl.eq("PAT2")
    kneels_spikes = p.play_type.isin(["qb_kneel", "qb_spike"]) | p.qb_kneel.eq(1) | p.qb_spike.eq(1)
    sack = p.sack.eq(1)
    scramble = p.qb_scramble.eq(1)
    dropback = p.play_type.eq("pass") | p.qb_dropback.eq(1) | scramble | sack
    run = p.play_type.eq("run")
    action = pd.Series(np.select([dropback, run], ["dropback", "run"], default=None), index=p.index)
    disposition = pd.Series(np.select(
        [deleted, nullified, flagged_penalty, kicks | tries | kneels_spikes, action.isna()],
        ["deleted", "nullified_or_no_play", "flagged_penalty", "special_teams_try_kneel_or_spike", "other"],
        default="included",
    ), index=p.index)
    cohort = disposition.eq("included")

    # Canonical chronology is already resolved per game. Give the legacy
    # preparer a dense order so its whole-frame fallback cannot change it.
    # Unflagged offsetting penalty rows still provide a pre-play official spot.
    penalty_spot = p.play_type_nfl.eq("PENALTY")
    preparation = p.assign(
        order_sequence=np.arange(len(p)), penalty=p.penalty.mask(penalty_spot, 1),
        qb_dropback=p.qb_dropback.mask(dropback, 1),
    )
    prepared, _ = prepare_frame(preparation)
    prepared = prepared.set_index("source_row").reindex(p.index)

    field = pd.to_numeric(p.yardline_100, errors="coerce")
    teams = p.posteam.notna() & p.defteam.notna() & p.posteam.ne(p.defteam)
    valid_field = teams & field.between(1, 99) & field.eq(field.round())
    td = p.touchdown.eq(1)
    safety = p.safety.eq(1)
    interception = p.interception.eq(1)
    fumble_lost = p.fumble_lost.eq(1)
    turnover = interception | fumble_lost
    compound_turnover = (interception & fumble_lost) | (turnover & p.fumbled_2_team.notna())
    unknown_score = td & (~(p.td_team.eq(p.posteam) | p.td_team.eq(p.defteam)) | safety)

    # Recover the marked event when the legacy preparer quarantines a missing
    # endpoint. Keep contradictory scoring and compound non-scoring changes unknown.
    fallback_event = pd.Series(np.select(
        [td & p.td_team.eq(p.posteam), td & p.td_team.eq(p.defteam), safety, fumble_lost,
         interception, sack, p.incomplete_pass.eq(1)],
        ["offense_td", "defense_td", "safety", "fumble_lost", "interception", "sack", "incomplete"],
        default="normal",
    ), index=p.index)
    event = prepared.event.fillna(fallback_event)
    supported = pd.Series(False, index=p.index)
    for name in ORDINARY_ACTIONS:
        supported |= action.eq(name) & event.isin(ACTION_EVENTS[name])
    event = event.where(supported & ~unknown_score & ~(compound_turnover & ~(td | safety)))

    # Check the immediate physical candidate, including pre-penalty spots.
    # A try/reset or a candidate with missing teams/spot is a barrier.
    physical = (run | dropback | kicks | tries | kneels_spikes | flagged_penalty | penalty_spot)
    next_play = (p.assign(_reset=tries | p.play_type.isin(["extra_point", "kickoff"])
                          | p.play_type_nfl.isin(["XP_KICK", "KICK_OFF"])
                          | p.extra_point_attempt.eq(1) | p.kickoff_attempt.eq(1))
                 .loc[physical & ~deleted, ["game_id", "posteam", "defteam", "yardline_100", "_reset"]]
                 .groupby("game_id", sort=False).shift(-1).reindex(p.index))
    receiving_field = pd.to_numeric(next_play.yardline_100, errors="coerce")
    observed_turnover_spot = (
        next_play._reset.eq(False) & next_play.posteam.eq(p.defteam) & next_play.defteam.eq(p.posteam)
        & receiving_field.between(1, 99) & receiving_field.eq(receiving_field.round())
        & prepared.gain_source.eq("next_physical_record")
        & prepared.next_yardline_100.eq(100 - receiving_field)
    )
    gain = prepared.gain
    end = field - gain
    scoring = event.isin(["offense_td", "defense_td", "safety"])
    usable = valid_field & event.notna() & (scoring | end.between(1, 99))
    usable &= ~turnover | scoring | observed_turnover_spot
    gain = gain.where(usable)
    endpoint_status = np.select(
        [~valid_field, event.isna(), turnover & ~scoring & gain.isna(), gain.isna()],
        ["unknown_start", "unknown_event", "unknown_turnover_endpoint", "unknown_scrimmage_endpoint"],
        default="known",
    )
    bins = pd.Series(gain_bin(gain), index=p.index)
    out = pd.DataFrame({
        "season": p.season, "game_id": p.game_id, "play_id": p.play_id,
        "source_row": p._original_row, "source_order_sequence": p.get("order_sequence"),
        "posteam": p.posteam, "defteam": p.defteam, "action": action,
        "yardline_100": field.where(valid_field).astype("Int64"),
        "event": event, "gain": gain.astype("Int64"),
        "end_yardline_100": (field - gain).astype("Int64"),
        "gain_source": prepared.gain_source.where(usable), "gain_bin": bins,
        "target": event + "|" + bins, "endpoint_status": endpoint_status,
        "is_sack": sack, "is_scramble": scramble, "is_interception": interception,
        "is_fumble_lost": fumble_lost, "compound_turnover": compound_turnover,
        "return_yards": p.get("return_yards"),
    }).loc[cohort].reset_index(drop=True)
    audit = {
        "chronology": chronology,
        "disposition": disposition.value_counts().to_dict(),
        "endpoints": out.endpoint_status.value_counts().to_dict(),
    }
    return out, audit
