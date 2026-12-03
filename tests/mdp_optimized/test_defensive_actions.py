import pandas as pd
import pytest

from football_transition.mdp_optimized.defensive_actions.bdb_ngs_chart_rules import (
    defensive_evidence,
    initial_rush_evidence,
    observed_stratum,
)


def test_exclusive_actions_require_evidence_for_skipping_earlier_rules():
    columns = ["pff_passCoverage", "pff_manZone", "bdb_rush_flags",
               "bdb_rush_positive_flags", "defenders_in_box"]
    plays = pd.DataFrame([
        ("Prevent", "Zone", 11, 5, 8),
        ("Cover-3", "Zone", 5, 5, 8),
        ("Cover-0", "Man", 11, 4, 7),
        ("Cover-1", "Man", 11, 4, 6),
        ("Cover-3", "Zone", 11, 4, 6),
        ("Cover-3", "Zone", 0, 0, 8),
        ("Cover-3", "Zone", 10, 4, 6),
        (None, "Zone", 11, 5, 8),
        ("Cover-3", "Other", 11, 4, 6),
        ("Miscellaneous", "Other", 11, 4, 6),
        ("Cover-3", "Zone", 11, 4, None),
        ("Cover-3", "Zone", 11, 5, None),
    ], columns=columns).assign(
        offense_personnel="1 RB, 1 TE, 3 WR",
        defense_personnel="4 DL, 2 LB, 5 DB",
        defense_man_zone_type="MAN_COVERAGE",
        number_of_pass_rushers=4,
        n_pass_rushers=4,
        n_blitzers=0,
        stratum="throw",
    )
    evidence = defensive_evidence(plays)

    assert evidence.defensive_action.fillna("unknown").tolist() == [
        "prevent", "aggressive", "aggressive", "balanced_man", "balanced_zone",
        "aggressive", "unknown", "unknown", "unknown", "unknown", "unknown", "aggressive",
    ]
    assert evidence.loc[0, ["bdb_prevent", "bdb_extra_rushers", "heavy_box"]].all()
    assert evidence.loc[1, "bdb_extra_rushers"]
    assert pd.isna(evidence.loc[1, "bdb_initial_rushers"])
    assert pd.isna(evidence.loc[5, "bdb_extra_rushers"])
    assert pd.isna(evidence.loc[6, "bdb_extra_rushers"])
    assert evidence.loc[5, "heavy_box"]
    # Each part alone settles a positive; a negative needs both parts known negative.
    assert evidence.aggressive.tolist()[1:7] == [True, True, False, False, True, pd.NA]
    assert evidence.aggressive.tolist()[10:] == [pd.NA, True]
    assert evidence.loc[5, "bdb_family"] == "zone"
    assert evidence.loc[5, "ngs_family"] == "man"
    assert evidence.ftn_blitz.eq(False).all()


def test_initial_rush_flags_only_count_the_defense_and_preserve_no_flags():
    plays = pd.DataFrame({"old_game_id": ["g", "g"], "play_id": [1, 2], "defensiveTeam": ["D", "D"]})
    players = pd.DataFrame({
        "old_game_id": ["g"] * 5, "play_id": [1, 1, 1, 1, 2], "nflId": [1, 2, 3, 4, 1],
        "teamAbbr": ["D", "D", "D", "O", "D"], "wasInitialPassRusher": [True, False, None, True, None],
    })

    evidence = initial_rush_evidence(plays, players)
    assert evidence.bdb_defenders.tolist() == [3, 1]
    assert evidence.bdb_rush_flags.tolist() == [2, 0]
    assert evidence.bdb_rush_positive_flags.tolist() == [1, 0]
    with pytest.raises(ValueError, match="Duplicate BDB player-play"):
        initial_rush_evidence(plays, pd.concat([players, players.iloc[:1]]))


def test_physical_cohort_keeps_turnovers_and_excludes_penalty_flags_from_both_sources():
    base = dict.fromkeys([
        "penalty", "play_deleted", "qb_kneel", "qb_spike", "two_point_attempt",
        "extra_point_attempt", "kickoff_attempt", "punt_attempt", "field_goal_attempt",
        "qb_dropback", "pass_attempt", "qb_scramble", "sack", "fumble_lost", "interception",
        "penaltyYards",
    ], 0)
    base.update(playNullifiedByPenalty="N", play_type="run", bdb_player_penalty=False)
    plays = pd.DataFrame([
        {**base, "fumble_lost": 1},
        {**base, "play_type": "pass", "qb_dropback": 1, "pass_attempt": 1, "interception": 1},
        {**base, "play_type": "pass", "qb_dropback": 1, "pass_attempt": 1, "sack": 1},
        {**base, "qb_dropback": 1, "qb_scramble": 1},
        {**base, "penalty": 1},
        {**base, "playNullifiedByPenalty": "Y"},
        {**base, "bdb_player_penalty": True},
        {**base, "penaltyYards": 5},
        {**base, "play_deleted": 1},
        {**base, "play_type": "no_play"},
        {**base, "two_point_attempt": 1},
        {**base, "qb_kneel": 1},
        {**base, "qb_spike": 1},
        {**base, "punt_attempt": 1},
        {**base, "kickoff_attempt": 1},
        {**base, "field_goal_attempt": 1},
        {**base, "extra_point_attempt": 1},
    ])

    strata = observed_stratum(plays)
    assert strata.dropna().to_dict() == {0: "run", 1: "throw", 2: "sack", 3: "scramble"}
