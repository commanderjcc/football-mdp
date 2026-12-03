"""Retrospective evidence for four reduced defensive actions."""

from __future__ import annotations

import pandas as pd

from football_transition.core.presnap import defense_count, offense_counts

PLAY_KEY = ["old_game_id", "play_id"]
BDB_KEY = {"gameId": "old_game_id", "playId": "play_id"}
# Named chart schemes distinguish explicit non-Prevent from unclassified chart rows.
PFF_NON_PREVENT = frozenset({
    "2-Man", "Bracket", "Cover-0", "Cover-1", "Cover-1 Double", "Cover-2", "Cover-3",
    "Cover-3 Cloud Left", "Cover-3 Cloud Right", "Cover-3 Double Cloud", "Cover-3 Seam",
    "Cover 6-Left", "Cover-6 Right", "Goal Line", "Quarters", "Red Zone",
})
ACTIONS = ("prevent", "aggressive", "balanced_man", "balanced_zone")


def observed_stratum(plays: pd.DataFrame) -> pd.Series:
    """Select clean physical snaps and describe their observed outcomes."""
    excluded_flags = [
        "penalty", "play_deleted", "qb_kneel", "qb_spike", "two_point_attempt",
        "extra_point_attempt", "kickoff_attempt", "punt_attempt", "field_goal_attempt",
    ]
    eligible = (
        plays.play_type.isin(["run", "pass"])
        & ~plays[excluded_flags].eq(1).any(axis=1)
        & plays.playNullifiedByPenalty.eq("N")
        & ~plays.penaltyYards.fillna(0).ne(0)
        & ~plays.bdb_player_penalty
    )
    stratum = pd.Series(pd.NA, index=plays.index, dtype="string")
    dropback = plays.qb_dropback.eq(1)
    stratum.loc[eligible & ~dropback & plays.play_type.eq("run")] = "run"
    stratum.loc[eligible & dropback] = "other_dropback"
    stratum.loc[eligible & dropback & plays.pass_attempt.eq(1)] = "throw"
    stratum.loc[eligible & dropback & plays.qb_scramble.eq(1)] = "scramble"
    stratum.loc[eligible & dropback & plays.sack.eq(1)] = "sack"
    return stratum


def initial_rush_evidence(plays: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Count only the listed defense's initial rush flags."""
    if players.duplicated([*PLAY_KEY, "nflId"]).any():
        raise ValueError("Duplicate BDB player-play key")
    defense = players.merge(plays[[*PLAY_KEY, "defensiveTeam"]], on=PLAY_KEY, validate="many_to_one")
    defense = defense.loc[defense.teamAbbr.eq(defense.defensiveTeam)].copy()
    flags = defense.wasInitialPassRusher
    defense["initial_flag_documented"] = flags.isin([0, 1])
    defense["initial_flag_positive"] = flags.eq(1).fillna(False)
    summary = defense.groupby(PLAY_KEY).agg(
        bdb_defenders=("nflId", "size"),
        bdb_rush_flags=("initial_flag_documented", "sum"),
        bdb_rush_positive_flags=("initial_flag_positive", "sum"),
    )
    if summary.bdb_defenders.gt(11).any():
        raise ValueError("More than 11 player rows for a BDB defense")
    return summary.reset_index()


def _count(values: pd.Series, *, minimum: int = 1) -> pd.Series:
    number = pd.to_numeric(values, errors="coerce")
    return number.where(number.between(minimum, 11) & number.eq(number.round())).astype("Int64")


def defensive_evidence(plays: pd.DataFrame) -> pd.DataFrame:
    """Preserve source fields, attach nullable attributes and assign the exclusive proxy."""
    evidence = plays.copy()
    coverage = evidence.pff_passCoverage
    evidence["bdb_prevent"] = pd.Series(pd.NA, index=evidence.index, dtype="boolean")
    evidence.loc[coverage.isin(PFF_NON_PREVENT), "bdb_prevent"] = False
    evidence.loc[coverage.eq("Prevent"), "bdb_prevent"] = True
    evidence["bdb_family"] = evidence.pff_manZone.map({"Man": "man", "Zone": "zone"}).astype("string")
    evidence["ngs_family"] = evidence.defense_man_zone_type.map(
        {"MAN_COVERAGE": "man", "ZONE_COVERAGE": "zone"}
    ).astype("string")

    flags = evidence.bdb_rush_flags
    positives = evidence.bdb_rush_positive_flags
    complete = flags.eq(11)
    evidence["bdb_initial_rushers"] = positives.where(complete).astype("Int64")
    evidence["bdb_extra_rushers"] = positives.ge(5).astype("boolean").where(complete | positives.ge(5))

    personnel = {
        value: offense_counts(value) for value in evidence.offense_personnel.dropna().unique()
    }
    blockers = {
        value: counts["off_ol"] + counts["off_te"] for value, counts in personnel.items()
        if counts is not None
    }
    evidence["potential_box_blockers"] = evidence.offense_personnel.map(blockers).astype("Int64")
    evidence["ngs_box"] = _count(evidence.defenders_in_box)
    evidence["ngs_db"] = evidence.defense_personnel.map(defense_count).astype("Int64")
    evidence["heavy_box"] = evidence.ngs_box.gt(evidence.potential_box_blockers)
    evidence["ngs_rushers"] = _count(evidence.number_of_pass_rushers)
    evidence["ftn_rushers"] = _count(evidence.n_pass_rushers)
    blitzers = _count(evidence.n_blitzers, minimum=0)
    evidence["ftn_blitz"] = blitzers.gt(0).where(~evidence.stratum.eq("run") | blitzers.gt(0))
    return assign_actions(evidence, evidence.bdb_extra_rushers)


def assign_actions(evidence: pd.DataFrame, extra_rushers: pd.Series) -> pd.DataFrame:
    """Set the aggressive attribute and the exclusive action from an extra-rusher decision."""
    # Aggressive merges extra rushers and a heavy box. Kleene OR: one known positive part
    # suffices, while a negative needs both parts known negative.
    evidence["aggressive"] = extra_rushers.astype("boolean") | evidence.heavy_box
    if "stratum" in evidence:
        runs = evidence.stratum.eq("run").fillna(False)
        evidence.loc[runs, "aggressive"] = evidence.loc[runs, "heavy_box"]
    prevent = evidence.bdb_prevent
    aggressive = evidence.aggressive
    family = evidence.bdb_family
    eligible_for_balanced = ~prevent & ~aggressive
    evidence["defensive_action"] = pd.Series(pd.NA, index=evidence.index, dtype="string")
    evidence.loc[prevent, "defensive_action"] = "prevent"
    evidence.loc[~prevent & aggressive, "defensive_action"] = "aggressive"
    evidence.loc[eligible_for_balanced & family.eq("man").fillna(False), "defensive_action"] = "balanced_man"
    evidence.loc[eligible_for_balanced & family.eq("zone").fillna(False), "defensive_action"] = "balanced_zone"
    return evidence
