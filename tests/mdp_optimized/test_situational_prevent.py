import pandas as pd
import pytest

from football_transition.mdp_optimized.defensive_actions.prevent_pooling import pool_prevent
from football_transition.mdp_optimized.defensive_actions.situational_prevent import (
    detect_prevent,
    legacy_detect_prevent,
    legacy_screen_prevent,
    screen_prevent,
    snap_alignment,
)


def test_legacy_prevent_uses_light_box_rule_and_preserves_missing_inputs():
    plays = pd.DataFrame({
        "bdb_initial_rushers": [3, 4, 3, 3, None],
        "ngs_box": [4, 4, 5, 4, 4],
        "ngs_db": [6, 6, 6, 5, 6],
    })
    assert legacy_detect_prevent(plays).tolist() == [True, False, False, False, pd.NA]


def test_situational_screen_uses_context_and_alignment_with_nullable_evidence():
    late = {
        "qtr": 4, "half_seconds_remaining": 110, "score_differential": -7, "yardline_100": 45,
        "defenders_in_box": 5, "defense_personnel": "3 DL, 2 LB, 6 DB",
        "number_of_pass_rushers": None, "n_pass_rushers": 3, "play_type": "run",
    }
    plays = pd.DataFrame([
        late,
        {**late, "score_differential": 7},
        {**late, "yardline_100": 20},
        {**late, "qtr": 2, "half_seconds_remaining": 90, "score_differential": 0},
        {**late, "qtr": 2, "half_seconds_remaining": 91},
        {**late, "number_of_pass_rushers": 5},
        {**late, "n_pass_rushers": 0},  # An invalid count cannot settle a five-man box.
        {**late, "n_pass_rushers": 0, "defenders_in_box": 4},
        {**late, "defenders_in_box": 6, "pff_passCoverage": "Prevent"},
    ])
    assert legacy_screen_prevent(plays).tolist() == [
        True, False, False, True, False, False, pd.NA, True, False,
    ]


def test_snap_alignment_is_direction_relative_and_needs_all_defenders():
    rows = []
    for play, direction in [(1, "right"), (2, "left"), (3, "right")]:
        key = {"old_game_id": "game", "play_id": play, "playDirection": direction}
        rows.append({**key, "club": "football", "x": 50, "nflId": None})
        players = [1, 1, 2, 3, 4, 5, 6, 7, 16, 20, 22]
        for player, depth in enumerate(players[:10] if play == 3 else players):
            rows.append({**key, "club": "DEF", "x": 50 + (depth if direction == "right" else -depth),
                         "nflId": player})
    plays = pd.DataFrame({"old_game_id": ["game"] * 3, "play_id": [1, 2, 3], "defensiveTeam": ["DEF"] * 3})
    positions = pd.Series({player: "SS" if player in [8, 9, 10] else "CB" for player in range(11)})
    out = snap_alignment(pd.DataFrame(rows), plays, positions)
    expected = {"old_game_id": "game", "on_line": 3, "deep_safeties": 3, "deep_safeties_20": 2}
    assert out.set_index("play_id").to_dict("index") == {1: expected, 2: expected}


def test_grid_options_change_only_their_respective_gates():
    late = {
        "qtr": 4, "half_seconds_remaining": 90, "score_differential": -16, "yardline_100": 45,
        "defenders_in_box": 5, "defense_personnel": "3 DL, 2 LB, 6 DB",
        "number_of_pass_rushers": 4, "on_line": 4, "deep_safeties": 2, "deep_safeties_20": 1,
    }
    plays = pd.DataFrame([
        late,
        {**late, "half_seconds_remaining": 91},
        {**late, "score_differential": -17},
        {**late, "score_differential": 0},
        {**late, "qtr": 2, "score_differential": -17},
        {**late, "deep_safeties_20": 2},
        {**late, "defenders_in_box": 4},  # The dime/light-box branch does not require deep safeties.
        {**late, "on_line": None, "deep_safeties": None, "deep_safeties_20": None, "defenders_in_box": 4},
    ])
    assert screen_prevent(plays, use_tracking=True, window_seconds=90, safety_depth=15, max_lead=16).tolist() == [
        True, False, False, False, True, True, True, True,
    ]
    assert screen_prevent(plays, use_tracking=True, window_seconds=90, safety_depth=20, max_lead=16).tolist() == [
        False, False, False, False, False, True, True, True,
    ]
    assert screen_prevent(plays, use_tracking=True, window_seconds=120, safety_depth=15, max_lead=None).tolist() == [
        True, True, True, False, True, True, True, True,
    ]


def test_tracking_detects_deep_shell_and_vetoes_a_crowded_line():
    base = {
        "qtr": 2, "half_seconds_remaining": 60, "score_differential": 0, "yardline_100": 60,
        "defenders_in_box": 5, "defense_personnel": "3 DL, 3 LB, 5 DB",
        "number_of_pass_rushers": 4, "n_pass_rushers": None, "on_line": 4, "deep_safeties": 2,
    }
    plays = pd.DataFrame([
        base, {**base, "on_line": 5},
        {**base, "on_line": None, "deep_safeties": None, "defense_personnel": "3 DL, 2 LB, 6 DB"},
    ])
    assert legacy_screen_prevent(plays).tolist() == [False, False, True]
    assert legacy_screen_prevent(plays, use_tracking=True).tolist() == [True, False, True]


def test_revised_default_prefers_tracking_and_allows_four_rushers():
    late = {
        "qtr": 4, "half_seconds_remaining": 60, "score_differential": -7, "yardline_100": 45,
        "defenders_in_box": 5, "defense_personnel": "3 DL, 2 LB, 6 DB",
        "number_of_pass_rushers": 4, "bdb_initial_rushers": 4, "on_line": 4, "deep_safeties": 2,
    }
    seven_db = {**late, "defense_personnel": "3 DL, 1 LB, 7 DB", "defenders_in_box": None}
    plays = pd.DataFrame([
        late,
        {**late, "bdb_initial_rushers": 5},
        {**late, "on_line": 5},
        {**late, "on_line": None, "deep_safeties": None},
        {**seven_db, "on_line": None, "deep_safeties": None},
        {**seven_db, "on_line": 5},
        {**late, "half_seconds_remaining": 120},
        {**late, "qtr": 2, "half_seconds_remaining": 120},
        {**late, "number_of_pass_rushers": 5, "defenders_in_box": 4, "on_line": None},
        {**late, "defenders_in_box": None, "on_line": None},
        {**late, "half_seconds_remaining": 121},
        {**late, "qtr": 2, "half_seconds_remaining": 121},
    ])
    assert screen_prevent(plays).tolist() == [
        False, False, False, False, True, True, False, False, False, pd.NA, False, False,
    ]
    assert detect_prevent(plays).tolist() == [True, False, False, False, True, False, True, True, False, pd.NA, False, False]
    assert detect_prevent(plays.drop(columns=["on_line", "deep_safeties"])).equals(screen_prevent(plays))


def test_pool_preserves_donor_only_run_assumption_and_normalizes_pass_endpoints():
    donor = {"normal|b04": 25, "normal|b12": 5}
    run = pool_prevent({}, donor)
    assert run is not None and run.assumption_only
    assert run.prior_weight == 1 and run.prior_plays == 30
    assert run.probabilities == pytest.approx({"normal|b04": 5 / 6, "normal|b12": 1 / 6})

    passing = pool_prevent({"incomplete|b04": 5}, donor)
    assert passing is not None and not passing.assumption_only
    assert passing.prior_weight == pytest.approx(50 / 55)
    assert passing.probabilities["incomplete|b04"] == pytest.approx(5 / 55)
    assert sum(passing.probabilities.values()) == pytest.approx(1)
    assert pool_prevent({"normal|b04": 1}, {}) is None
    with pytest.raises(ValueError, match="strength"):
        pool_prevent({}, donor, strength=0)
