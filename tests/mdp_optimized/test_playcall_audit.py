"""Protect against selection bias and fabricated defensive evidence in the audit."""
import numpy as np
import pandas as pd
import pytest

from football_transition.mdp_optimized.playcall_audit import (
    cohort,
    join_unique,
    label,
    prevent_classifier,
    prevent_metrics,
)


def snap(**changes):
    row = {
        "play_type": "pass", "qb_dropback": 1, "qb_scramble": 0,
        "defenders_in_box": 6, "number_of_pass_rushers": 4, "n_blitzers": 0,
        "offense_personnel": "1 RB, 1 TE, 3 WR", "defense_personnel": "4 DL, 2 LB, 5 DB",
        "defense_man_zone_type": "ZONE_COVERAGE", "defense_coverage_type": "COVER_3",
        "run_location": None, "run_gap": None, "pass_length": "short", "route": "HITCH",
        "is_screen_pass": False,
    }
    return row | changes


def test_run_zero_blitz_does_not_manufacture_balanced_or_run_focused_package():
    p = label(pd.DataFrame([snap(play_type="run", qb_dropback=0, defenders_in_box=8,
                                 run_location="middle", pass_length=None)]))
    assert p.offense_action.iloc[0] == "interior_run"
    assert p.heavy_box_unresolved.iloc[0]
    assert p.defense_action.iloc[0] == "unknown"


def test_prevent_precedence_and_positive_pressure_with_four_rushers():
    p = label(pd.DataFrame([
        snap(defense_coverage_type="PREVENT", n_blitzers=2, defenders_in_box=8),
        snap(n_blitzers=1, defenders_in_box=8),
        snap(defenders_in_box=8),
        snap(defense_man_zone_type="MAN_COVERAGE", defense_coverage_type="COVER_1"),
    ]))
    assert p.defense_action.tolist() == ["prevent", "pressure", "run_focused", "balanced_man"]


def test_missing_counts_conflicts_and_zero_box_do_not_default_to_balanced():
    p = label(pd.DataFrame([
        snap(n_blitzers=np.nan, number_of_pass_rushers=0),
        snap(defenders_in_box=0),
        snap(defense_man_zone_type="MAN_COVERAGE"),
        snap(n_blitzers=np.nan, number_of_pass_rushers=45),
    ]))
    assert p.defense_action.eq("unknown").all()


def test_sack_and_scramble_are_not_labeled_as_pass_depth_or_designed_runs():
    p = label(pd.DataFrame([
        snap(pass_length=None, route="", sack=1),
        snap(play_type="run", qb_dropback=0, qb_scramble=1, pass_length=None, run_gap="end"),
        snap(pass_length=None, is_screen_pass=True, sack=1),
    ]))
    assert p.offense_action.tolist() == ["unknown", "unknown", "screen"]


def test_outcomes_and_tactical_state_do_not_change_action_labels():
    original = pd.DataFrame([snap()])
    altered = original.assign(yards_gained=90, touchdown=1, sack=1, interception=1,
                              down=4, ydstogo=30, game_seconds_remaining=1, score_differential=-20)
    columns = ["offense_action", "defense_action"]
    pd.testing.assert_frame_equal(label(original)[columns], label(altered)[columns])


def test_no_play_offsetting_flags_excluded_and_turnovers_retained():
    rows = pd.DataFrame([
        snap(play_type="no_play", qb_scramble=1, penalty=0),
        snap(interception=1), snap(fumble_lost=1), snap(two_point_attempt=1), snap(qb_spike=1),
    ])
    for field in ["qb_kneel", "qb_spike", "two_point_attempt", "penalty", "play_deleted"]:
        if field not in rows:
            rows[field] = 0
    assert cohort(rows).index.tolist() == [1, 2]


def test_duplicate_key_join_fails_and_missing_matches_are_retained():
    left = pd.DataFrame({"id": [1, 2]})
    with pytest.raises(ValueError, match="Duplicate"):
        join_unique(left, pd.DataFrame({"id": [1, 1]}), ["id"])
    joined = join_unique(left, pd.DataFrame({"id": [1], "value": [3]}), ["id"])
    assert len(joined) == 2 and pd.isna(joined.value.iloc[1])


def test_prevent_missing_features_count_against_total_recall():
    p = label(pd.DataFrame([
        snap(defense_coverage_type="PREVENT", number_of_pass_rushers=3, defenders_in_box=4,
             defense_personnel="3 DL, 1 LB, 7 DB"),
        snap(defense_coverage_type="PREVENT", number_of_pass_rushers=0),
        snap(number_of_pass_rushers=3),
    ]))
    result = prevent_metrics(p)[0]
    assert result["tp"] == 1 and result["fp"] == 1
    assert result["prevent_excluded_missing"] == 1
    assert result["recall_eligible"] == 1 and result["recall_all_charted"] == 0.5


def test_prevent_diagnostic_tree_does_not_train_on_check_season_labels():
    rows = [snap(season=y, defense_coverage_type="PREVENT" if i < 25 else "COVER_3",
                 defenders_in_box=3 if i < 25 else 6)
            for y in [2021, 2022] for i in range(100)]
    p = label(pd.DataFrame(rows))
    before = prevent_classifier(p)
    p.loc[p.season.eq(2022), "defense_coverage_type"] = "PREVENT"
    after = prevent_classifier(p)
    assert before["tree"] == after["tree"]
    assert before["training_rows"] == after["training_rows"] == 100
    assert before["check_prevent"] == 25 and after["check_prevent"] == 100
