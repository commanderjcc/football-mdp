from dataclasses import replace

import pytest

from football_transition.explainable.mdp import (
    GameState,
    PenaltyEnforcement,
    TransitionOutcome,
    UnsupportedTransitionError,
    advance_period,
    apply_outcome,
    model_features,
)


@pytest.fixture
def state():
    return GameState("KC", "BUF", 70, offense_score=7, defense_score=3)


def test_predictor_contract_cannot_see_strategic_state(state):
    difficult = replace(state, down=4, yards_to_go=1, quarter=4, seconds_remaining=240, offense_score=30)
    assert model_features(state, "run") == model_features(difficult, "run") == {
        "action": "run", "yardline_100": 70
    }
    with pytest.raises(ValueError, match="unavailable"):
        model_features(state, "unattributed_penalty")


@pytest.mark.parametrize(
    ("down", "distance", "gain", "expected_offense", "expected_yardline", "expected_down", "expected_distance"),
    [
        (1, 10, 3, "KC", 67, 2, 7),
        (2, 7, -4, "KC", 74, 3, 11),
        (3, 1, 1, "KC", 69, 1, 10),
        (4, 1, 0, "BUF", 30, 1, 10),
        (4, 1, 2, "KC", 68, 1, 10),
    ],
)
def test_down_and_distance_rules(
    state, down, distance, gain, expected_offense, expected_yardline, expected_down, expected_distance
):
    original = replace(state, down=down, yards_to_go=distance)
    result = apply_outcome(original, "run", TransitionOutcome("normal", gain), elapsed_seconds=6)
    assert (result.offense, result.yardline_100, result.down, result.yards_to_go) == (
        expected_offense, expected_yardline, expected_down, expected_distance
    )
    assert result.scores == {"KC": 7, "BUF": 3}
    assert result.seconds_remaining == 894
    assert original.seconds_remaining == 900


def test_goal_to_go_and_incomplete_clock(state):
    near_goal = replace(state, yardline_100=12, yards_to_go=2)
    first = apply_outcome(near_goal, "run", TransitionOutcome("normal", 4), elapsed_seconds=5)
    assert (first.down, first.yards_to_go) == (1, 8)
    incomplete = apply_outcome(first, "dropback", TransitionOutcome("incomplete", 0), elapsed_seconds=3)
    assert (incomplete.yardline_100, incomplete.down, incomplete.yards_to_go) == (8, 2, 8)
    assert incomplete.clock_restart == "snap"


@pytest.mark.parametrize("event", ["interception", "fumble_lost"])
def test_intrinsic_turnover_flips_field_and_scores(state, event):
    result = apply_outcome(state, "dropback", TransitionOutcome(event, -15), elapsed_seconds=9)
    assert (result.offense, result.defense, result.yardline_100) == ("BUF", "KC", 15)
    assert (result.offense_score, result.defense_score) == (3, 7)


@pytest.mark.parametrize(("event", "scorer"), [("offense_td", "KC"), ("defense_td", "BUF")])
def test_touchdowns_follow_scorer_and_offer_correct_try_features(state, event, scorer):
    result = apply_outcome(state, "dropback", TransitionOutcome(event, 0), elapsed_seconds=8)
    assert result.phase == "try"
    assert result.offense == scorer
    assert result.scores[scorer] == state.scores[scorer] + 6
    assert model_features(result, "extra_point")["yardline_100"] == 15
    assert model_features(result, "two_point_run")["yardline_100"] == 2
    kicked = apply_outcome(result, "extra_point", TransitionOutcome("kick_made", 0), elapsed_seconds=0)
    assert kicked.scores[scorer] == state.scores[scorer] + 7
    assert (kicked.phase, kicked.offense, kicked.yardline_100) == ("kickoff", scorer, 65)


def test_two_point_scores_do_not_change_next_kicking_team(state):
    attempt = replace(state, phase="try", yardline_100=2, yards_to_go=2)
    result = apply_outcome(
        attempt, "two_point_pass", TransitionOutcome("defensive_two_point", 0), elapsed_seconds=0
    )
    assert result.scores == {"KC": 7, "BUF": 5}
    assert (result.phase, result.offense) == ("kickoff", "KC")
    with pytest.raises(ValueError, match="do not consume"):
        apply_outcome(attempt, "two_point_run", TransitionOutcome("two_point_success", 2), elapsed_seconds=2)


def test_safety_awards_opponent_two_then_original_offense_free_kicks(state):
    result = apply_outcome(state, "run", TransitionOutcome("safety", -30), elapsed_seconds=6)
    assert (result.phase, result.offense, result.yardline_100) == ("free_kick", "KC", 80)
    assert result.scores == {"KC": 7, "BUF": 5}


def test_kick_changes_and_retained_kickoffs_use_actor_coordinates(state):
    kickoff = replace(state, phase="kickoff", yardline_100=65)
    received = apply_outcome(kickoff, "kickoff", TransitionOutcome("normal", 35), elapsed_seconds=6)
    assert (received.offense, received.yardline_100, received.phase) == ("BUF", 70, "scrimmage")
    recovered = apply_outcome(kickoff, "kickoff", TransitionOutcome("kick_recovered", 10), elapsed_seconds=2)
    assert (recovered.offense, recovered.yardline_100, recovered.down) == ("KC", 55, 1)


def test_field_goal_rules_use_enforced_end_spot(state):
    kicking = replace(state, yardline_100=30, down=4)
    made = apply_outcome(kicking, "field_goal", TransitionOutcome("kick_made", 0), elapsed_seconds=4)
    assert made.scores["KC"] == 10
    assert made.phase == "kickoff"
    # A kick from the 37, missed without a return, gives BUF its own 37.
    missed = apply_outcome(kicking, "field_goal", TransitionOutcome("kick_missed", -7), elapsed_seconds=4)
    assert (missed.offense, missed.yardline_100) == ("BUF", 63)
    with pytest.raises(UnsupportedTransitionError, match="down administration"):
        apply_outcome(
            kicking, "field_goal", TransitionOutcome("kick_blocked", -3, possession_changed=False),
            elapsed_seconds=4,
        )


def test_unadjudicated_penalties_and_own_recovered_punts_fail_explicitly(state):
    with pytest.raises(UnsupportedTransitionError, match="PenaltyEnforcement"):
        apply_outcome(state, "run", TransitionOutcome("penalty", -5), elapsed_seconds=0)
    with pytest.raises(UnsupportedTransitionError, match="new-series"):
        apply_outcome(state, "punt", TransitionOutcome("kick_recovered", -5), elapsed_seconds=5)
    replayed = apply_outcome(
        state, "run", TransitionOutcome("penalty", -5, penalty=PenaltyEnforcement(replay_down=True)),
        elapsed_seconds=0,
    )
    assert (replayed.down, replayed.yards_to_go, replayed.yardline_100) == (1, 15, 75)
    first = apply_outcome(
        replace(state, down=3), "dropback",
        TransitionOutcome("penalty", 5, penalty=PenaltyEnforcement(replay_down=False, automatic_first_down=True)),
        elapsed_seconds=0,
    )
    assert (first.down, first.yards_to_go, first.yardline_100) == (1, 10, 65)


def test_invalid_outcome_geometry_is_not_silently_clipped(state):
    with pytest.raises(ValueError, match="goal lines"):
        apply_outcome(state, "run", TransitionOutcome("normal", 80), elapsed_seconds=4)
    with pytest.raises(ValueError, match="zero net gain"):
        apply_outcome(state, "dropback", TransitionOutcome("incomplete", 1), elapsed_seconds=4)
    with pytest.raises(TypeError, match="elapsed_seconds"):
        apply_outcome(state, "run", TransitionOutcome("normal", 3))


def test_boundaries_require_period_and_halftime_administration(state):
    ending = replace(state, seconds_remaining=5)
    result = apply_outcome(ending, "run", TransitionOutcome("normal", 3), elapsed_seconds=5)
    assert (result.phase, result.resume_phase) == ("period_end", "scrimmage")
    next_quarter = advance_period(result)
    assert (next_quarter.quarter, next_quarter.seconds_remaining, next_quarter.yardline_100) == (2, 900, 67)
    halftime = replace(result, quarter=2)
    with pytest.raises(ValueError, match="second-half"):
        advance_period(halftime)
    second_half = advance_period(halftime, second_half_kicking_team="BUF")
    assert (second_half.quarter, second_half.phase, second_half.offense) == (3, "kickoff", "BUF")
    assert second_half.scores == state.scores
    final = advance_period(replace(result, quarter=4))
    assert final.phase == "final"
    with pytest.raises(UnsupportedTransitionError, match="overtime"):
        advance_period(replace(result, quarter=4, offense_score=7, defense_score=7))


def test_zero_clock_touchdown_still_allows_untimed_try(state):
    result = apply_outcome(
        replace(state, seconds_remaining=4), "dropback", TransitionOutcome("offense_td", 70), elapsed_seconds=4
    )
    assert (result.phase, result.seconds_remaining) == ("try", 0)
    after_try = apply_outcome(result, "extra_point", TransitionOutcome("kick_made", 0), elapsed_seconds=0)
    assert after_try.phase == "period_end"


@pytest.mark.parametrize(
    ("quarter", "seconds", "restart"), [(1, 100, "ready"), (2, 100, "snap"), (4, 400, "ready"), (4, 250, "snap")]
)
def test_out_of_bounds_clock_restart_is_a_rule_not_a_predictor(state, quarter, seconds, restart):
    result = apply_outcome(
        replace(state, quarter=quarter, seconds_remaining=seconds),
        "run", TransitionOutcome("normal", 3, out_of_bounds=True), elapsed_seconds=5,
    )
    assert result.clock_restart == restart


def test_interrupted_intended_spike_uses_supported_sack_mechanism():
    state = GameState("A", "B", 50, down=2, yards_to_go=10)
    result = apply_outcome(state, "spike", TransitionOutcome("sack", -2), elapsed_seconds=3)
    assert result.down == 3 and result.yards_to_go == 12 and result.yardline_100 == 52
