import numpy as np
import pandas as pd
import pytest

from football_transition.explainable.data import FEATURES, action_support, gain_bin, prepare_frame


def records(*rows):
    defaults = {"game_id": "2024_01_A_B", "season": 2024, "play_id": 1, "play_type": "run",
                "posteam": "A", "defteam": "B", "yardline_100": 50, "yards_gained": 3,
                "qtr": 1, "game_half": "Half1", "game_seconds_remaining": 3500}
    return pd.DataFrame([defaults | {"play_id": i + 1} | row for i, row in enumerate(rows)])


def test_bins_are_fixed_and_zero_is_distinct():
    assert list(gain_bin([-11, -10, -1, 0, 1, 60])) == ["b00", "b01", "b03", "b04", "b05", "b16"]
    assert gain_bin(0) == "b04"
    assert gain_bin(np.nan) is None
    assert "offense_td|b16" in action_support("run")
    assert FEATURES == ["action", "yardline_100"]


def test_scramble_is_dropback_and_downs_are_not_intrinsic_turnover():
    frame, _ = prepare_frame(records(
        {"qb_scramble": 1, "qb_dropback": 1, "yards_gained": 3, "down": 4, "ydstogo": 7},
        {"posteam": "B", "defteam": "A", "yardline_100": 53},
    ))
    row = frame.iloc[0]
    assert row.action == "dropback"
    assert row.event == "normal"
    assert row.gain == 3
    assert not row.possession_changed
    assert row.observed_next_possession_changed


def test_kickoff_has_kicking_team_perspective():
    frame, _ = prepare_frame(records(
        {"play_type": "kickoff", "posteam": "B", "defteam": "A", "yardline_100": 35},
        {"posteam": "B", "defteam": "A", "yardline_100": 70},
    ))
    row = frame.iloc[0]
    assert row.action == "kickoff"
    assert row.source_posteam == "A"
    assert row.yardline_100 == 65
    assert row.next_yardline_100 == 30
    assert row.gain == 35
    assert row.possession_changed


def test_penalty_uses_enforced_endpoint_and_does_not_invent_automatic_first_down():
    frame, _ = prepare_frame(records(
        {"play_type": "no_play", "penalty": 1, "penalty_team": "B", "penalty_type": "Defensive Offside",
         "first_down_penalty": 1, "yards_gained": 0},
        {"yardline_100": 45},
    ))
    row = frame.iloc[0]
    assert row.action == "unattributed_penalty"
    assert row.event == "penalty"
    assert row.gain == 5
    assert row.penalty_side == "defense"
    assert not row.first_down_penalty
    assert row.observed_first_down_penalty


def test_scores_and_phase_end_not_reset_spots():
    for item, event, gain, points in [
        ({"touchdown": 1, "td_team": "A", "yardline_100": 7}, "offense_td", 7, 6),
        ({"touchdown": 1, "td_team": "B", "yardline_100": 40}, "defense_td", -60, 0),
        ({"play_type": "field_goal", "field_goal_result": "made"}, "kick_made", 0, 3),
        ({"play_type": "extra_point", "extra_point_result": "good"}, "kick_made", 0, 1),
        ({"two_point_attempt": 1, "two_point_conv_result": "success", "yardline_100": 2},
         "two_point_success", 0, 2),
    ]:
        frame, _ = prepare_frame(records(item))
        assert len(frame) == 1
        assert frame.iloc[0].event == event
        assert frame.iloc[0].gain == gain
        assert frame.iloc[0].offense_points == points


def test_unknown_penalty_endpoint_quarantined_and_admin_not_a_snap():
    frame, audit = prepare_frame(records({"play_type": "no_play", "penalty": 1},
                                         {"play_type": None, "posteam": None}))
    assert frame.empty
    assert audit["row_disposition"]["unknown_enforced_endpoint"] == 1
    assert audit["row_disposition"]["administrative_or_unsupported_play_type"] == 1


def test_duplicate_source_keys_raise():
    raw = records({}, {})
    raw.loc[1, "play_id"] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_frame(raw)


def test_order_sequence_not_play_id_controls_next_endpoint():
    # A corrected upstream play can have a later play_id but an earlier order_sequence.
    frame, _ = prepare_frame(records(
        {"play_id": 10, "order_sequence": 10, "play_type": "punt", "yardline_100": 70},
        {"play_id": 30, "order_sequence": 20, "posteam": "B", "defteam": "A", "yardline_100": 80},
        {"play_id": 20, "order_sequence": 30, "posteam": "B", "defteam": "A", "yardline_100": 75},
    ))
    assert frame.iloc[0].gain == 50  # End at receiving own20, not receiving own25.
    assert frame.iloc[0].event == "normal"


def test_blocked_recovery_uses_explicit_physical_team_not_next_down_possession():
    targets = []
    for next_actor, next_opponent, next_field in [("A", "B", 70), ("B", "A", 30)]:
        frame, _ = prepare_frame(records(
            {"play_type": "field_goal", "field_goal_result": "blocked", "yardline_100": 60,
             "desc": "Kick is blocked, recovered by A-5 at A 30."},
            {"posteam": next_actor, "defteam": next_opponent, "yardline_100": next_field},
        ))
        targets.append(frame.iloc[0].target)
        assert not frame.iloc[0].possession_changed
    assert targets == ["kick_recovered|b01", "kick_recovered|b01"]


def test_unknown_blocked_recovery_is_quarantined():
    frame, audit = prepare_frame(records(
        {"play_type": "field_goal", "field_goal_result": "blocked", "desc": "Kick is blocked."},
        {"posteam": "B", "defteam": "A", "yardline_100": 50},
    ))
    assert "field_goal" not in frame.action.to_list()
    assert audit["row_disposition"]["ambiguous_blocked_kick_recovery"] == 1


def test_successful_kick_with_postplay_penalty_keeps_score():
    frame, _ = prepare_frame(records({"play_type": "extra_point", "extra_point_result": "good",
                                      "penalty": 1, "penalty_type": "Unnecessary Roughness"}))
    assert frame.iloc[0].event == "kick_made"
    assert frame.iloc[0].offense_points == 1
    assert frame.iloc[0].penalty
