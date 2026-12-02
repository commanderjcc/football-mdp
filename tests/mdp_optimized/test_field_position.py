import pandas as pd

from football_transition.mdp_optimized.field_position.chronological_endpoints import (
    REQUIRED_COLUMNS,
    ordinary_play_outcomes,
)


def records(*rows):
    defaults = dict.fromkeys(REQUIRED_COLUMNS, 0)
    defaults.update(season=2024, game_id="A", play_type="run", play_type_nfl="RUSH",
                    posteam="A", defteam="B", yardline_100=50, yards_gained=3,
                    game_half="Half1", qtr=1, td_team=None, fumbled_2_team=None)
    return pd.DataFrame([defaults | {"play_id": i, "order_sequence": i} | row
                         for i, row in enumerate(rows, start=1)])


def test_cohort_keeps_sacks_scrambles_and_only_ordinary_plays():
    raw = records(
        {}, {"qb_scramble": 1}, {"play_type": "pass", "sack": 1, "yards_gained": -7},
        {"penalty": 1}, {"play_type_nfl": "PENALTY"}, {"play_type": "no_play", "qb_dropback": 1},
        {"play_deleted": 1}, {"qb_kneel": 1}, {"qb_spike": 1}, {"two_point_attempt": 1},
        {"extra_point_attempt": 1}, {"punt_attempt": 1}, {"field_goal_attempt": 1}, {"kickoff_attempt": 1},
        {"play_type": "punt"}, {"play_type": "field_goal"}, {"play_type": "kickoff"},
        {"play_type": "extra_point"}, {"play_type_nfl": "PAT2"},
    )
    plays, audit = ordinary_play_outcomes(raw)
    assert plays.play_id.tolist() == [1, 2, 3]
    assert plays.action.tolist() == ["run", "dropback", "dropback"]
    assert plays.event.tolist() == ["normal", "normal", "sack"]
    assert plays.is_scramble.tolist() == [False, True, False]
    assert plays.gain.tolist() == [3, 3, -7]
    assert sum(audit["disposition"].values()) == len(raw)


def test_interceptions_and_fumbles_use_offense_relative_official_spot():
    raw = records(
        {"play_id": 90, "play_type": "pass", "interception": 1, "yardline_100": 70, "return_yards": 13},
        {"play_id": 20, "play_type": "no_play", "play_type_nfl": "TIMEOUT", "yardline_100": 64},
        {"play_id": 40, "play_type": "no_play", "play_type_nfl": "PENALTY",
         "posteam": "B", "defteam": "A", "yardline_100": 61},
        {"play_id": 30, "order_sequence": 5, "posteam": "B", "defteam": "A", "yardline_100": 66,
         "fumble_lost": 1, "return_yards": 4},
        {"play_id": 10, "order_sequence": 6, "posteam": "A", "defteam": "B", "yardline_100": 74},
        {"game_id": "B", "order_sequence": None},
    ).iloc[[4, 0, 2, 3, 1, 5]]
    plays, audit = ordinary_play_outcomes(raw)
    first, second = plays.iloc[0], plays.iloc[1]
    assert audit["chronology"]["source_order_fallback_games"] == ["B"]
    assert first.play_id == 90
    assert first.source_row == 1
    assert first.event == "interception"
    assert first.end_yardline_100 == 39
    assert first.gain == 31
    assert second.event == "fumble_lost"
    assert second.end_yardline_100 == 26
    assert second.gain == 40


def test_terminal_scoring_endpoints_ignore_next_phase():
    raw = records(
        {"touchdown": 1, "td_team": "A", "yardline_100": 6},
        {"play_type": "extra_point", "yardline_100": 15},
        {"play_type": "pass", "interception": 1, "touchdown": 1, "td_team": "B", "yardline_100": 41},
        {"play_type": "kickoff", "yardline_100": 35},
        {"safety": 1, "yardline_100": 97},
        {"game_id": "B", "yards_gained": 1, "yardline_100": 1},
        {"game_id": "C", "touchdown": 1, "td_team": None, "yardline_100": 2, "yards_gained": 2},
    )
    plays, _ = ordinary_play_outcomes(raw)
    assert plays.iloc[:3].event.tolist() == ["offense_td", "defense_td", "safety"]
    assert plays.iloc[:3].gain.tolist() == [6, -59, -3]
    assert plays.iloc[:3].end_yardline_100.tolist() == [0, 100, 100]
    assert plays.iloc[1].is_interception
    assert plays.iloc[3:].target.isna().all()
    assert plays.iloc[3:].endpoint_status.tolist() == ["unknown_scrimmage_endpoint", "unknown_event"]


def test_unresolved_turnovers_stay_in_cohort_without_inventing_spots():
    turnover = {"play_type": "pass", "interception": 1, "yardline_100": 65}
    opponent = {"posteam": "B", "defteam": "A", "yardline_100": 65}
    raw = records(
        turnover, opponent | {"game_half": "Half2"},
        turnover, opponent | {"play_type": "extra_point"},
        turnover, opponent | {"yardline_100": None}, opponent,
        turnover, {},
        turnover | {"fumble_lost": 1}, opponent,
        turnover,
    )
    plays, audit = ordinary_play_outcomes(raw)
    interceptions = plays.loc[plays.is_interception]
    assert interceptions.endpoint_status.tolist() == [
        "unknown_turnover_endpoint", "unknown_turnover_endpoint", "unknown_turnover_endpoint",
        "unknown_turnover_endpoint", "unknown_event", "unknown_turnover_endpoint",
    ]
    assert interceptions.event.dropna().eq("interception").sum() == 5
    assert interceptions.target.isna().all()
    assert audit["endpoints"]["unknown_turnover_endpoint"] == 5
