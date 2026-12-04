from dataclasses import replace
from importlib.resources import files

import numpy as np
import pytest

from football_transition.core.rules import GameState, TransitionOutcome, apply_outcome
from football_transition.penalty import PenaltyModel, enforce_foul, resolve_snap
from football_transition.penalty.rules import LIVE_FOULS, PRESNAP_FOULS


def test_half_distance_both_ends():
    offense = GameState("BUF", "KC", 97)
    defense = GameState("BUF", "KC", 3, yards_to_go=3)
    assert enforce_foul(offense, PRESNAP_FOULS["offense_presnap_5"]).yardline_100 == 98.5
    assert enforce_foul(defense, PRESNAP_FOULS["defense_presnap_5"]).yardline_100 == 1.5


@pytest.mark.parametrize(("yardline", "yards", "spot"), [(30, 24, 6), (8, 13, 1), (1.5, 8, 0.75)])
def test_dpi_spot_and_first_down(yardline, yards, spot):
    state = GameState("BUF", "KC", yardline, down=3, yards_to_go=5)
    foul = replace(LIVE_FOULS["defense_pass_interference"], yards=yards)
    result = enforce_foul(state, foul, play_elapsed_seconds=4)
    assert (result.yardline_100, result.down, result.yards_to_go) == (spot, 1, spot)
    assert result.seconds_remaining == 896


def test_holding_discards_play_and_replays_with_fixed_line_to_gain():
    state = GameState("BUF", "KC", 50, down=2, yards_to_go=7)
    clean = apply_outcome(state, "run", TransitionOutcome("normal", 20), elapsed_seconds=6)
    result = resolve_snap(state, "run", clean, 6, LIVE_FOULS["offense_holding_10"])
    assert (result.yardline_100, result.down, result.yards_to_go) == (60, 2, 17)
    assert result.seconds_remaining == 894


def test_loss_of_down_on_fourth():
    state = GameState("BUF", "KC", 40, down=4, yards_to_go=4, offense_score=7, defense_score=3)
    result = enforce_foul(state, LIVE_FOULS["intentional_grounding"], play_elapsed_seconds=3)
    assert (result.offense, result.defense, result.yardline_100, result.down) == ("KC", "BUF", 50, 1)
    assert result.scores == state.scores
    assert result.seconds_remaining == 897


def test_end_of_play_foul_adds_to_gain():
    state = GameState("BUF", "KC", 60, down=2)
    clean = apply_outcome(state, "run", TransitionOutcome("normal", 12), elapsed_seconds=5)
    foul = LIVE_FOULS["defense_personal_15"]
    result = resolve_snap(state, "run", clean, 5, foul)
    assert (result.yardline_100, result.down, result.yards_to_go) == (33, 1, 10)
    assert result.seconds_remaining == clean.seconds_remaining
    assert resolve_snap(state, "run", clean, 5, foul, accept=lambda enforced, clean: False) == clean


def test_decline_when_gain_beats_penalty_and_both_award_first():
    state = GameState("BUF", "KC", 45, down=3)
    foul = LIVE_FOULS["defense_holding_5"]
    clean = apply_outcome(state, "dropback", TransitionOutcome("normal", 18), elapsed_seconds=4)
    assert resolve_snap(state, "short_pass", clean, 4, foul) == clean


def test_presnap_whistle_uses_no_live_clock_and_awards_earned_first():
    state = GameState("BUF", "KC", 48, down=3, yards_to_go=4)
    foul = PRESNAP_FOULS["defense_presnap_5"]
    result = resolve_snap(state, "run", None, 0, foul)
    assert (result.yardline_100, result.down, result.yards_to_go) == (43, 1, 10)
    assert result.seconds_remaining == state.seconds_remaining


def test_defensive_foul_keeps_scoring_endpoint():
    state = GameState("BUF", "KC", 35)
    clean = apply_outcome(state, "dropback", TransitionOutcome("offense_td", 35), elapsed_seconds=3)
    assert resolve_snap(state, "long_pass", clean, 3, LIVE_FOULS["defense_holding_5"]) == clean


def test_offense_accepts_defensive_foul_on_interception():
    state = GameState("BUF", "KC", 35)
    clean = apply_outcome(state, "dropback", TransitionOutcome("interception", 10), elapsed_seconds=3)
    result = resolve_snap(state, "long_pass", clean, 3, LIVE_FOULS["defense_holding_5"])
    assert (result.offense, result.yardline_100, result.down, result.yards_to_go) == ("BUF", 30, 1, 10)


def test_defense_declines_offensive_holding_on_interception():
    state = GameState("BUF", "KC", 35)
    clean = apply_outcome(state, "dropback", TransitionOutcome("interception", 10), elapsed_seconds=3)
    assert resolve_snap(state, "long_pass", clean, 3, LIVE_FOULS["offense_holding_10"]) == clean


def test_hazard_probabilities_and_caller_rng(tmp_path):
    path = tmp_path / "penalty_model.json"
    path.write_bytes(files("football_transition.penalty").joinpath("penalty_model.json").read_bytes())
    model = PenaltyModel.load(path)
    state = GameState("BUF", "KC", 30, down=3, yards_to_go=7)
    assert model.presnap_proba(state) == PenaltyModel.load().predict_proba(state)
    for call in (None, "run", "screen", "short_pass", "long_pass"):
        law = model.predict_proba(state, call)
        assert sum(law.values()) == pytest.approx(1)
        assert all(0 < p < 1 for p in law.values())
        a, b = np.random.default_rng(42), np.random.default_rng(42)
        assert [model.sample(state, call, rng=a) for _ in range(75)] == [
            model.sample(state, call, rng=b) for _ in range(75)
        ]
    assert model.live_proba(state, "screen") == model.live_proba(state, "short_pass", defensive_call="prevent")
    assert model.live_proba(state, "long_pass") == PenaltyModel.load().live_proba(state, "long_pass")


def test_defense_declines_holding_that_would_replay_third_down():
    state = GameState("BUF", "KC", 50, down=3, yards_to_go=10)
    clean = apply_outcome(state, "dropback", TransitionOutcome("incomplete", 0), elapsed_seconds=5)
    assert resolve_snap(state, "short_pass", clean, 5, LIVE_FOULS["offense_holding_10"]) == clean
    first = GameState("BUF", "KC", 50)
    run = apply_outcome(first, "run", TransitionOutcome("normal", 2), elapsed_seconds=5)
    held = resolve_snap(first, "run", run, 5, LIVE_FOULS["offense_holding_10"])
    assert (held.yardline_100, held.down, held.yards_to_go) == (60, 1, 20)


def test_roughing_on_fourth_down_incompletion_keeps_ball_from_previous_spot():
    state = GameState("BUF", "KC", 40, down=4, yards_to_go=6)
    clean = apply_outcome(state, "dropback", TransitionOutcome("incomplete", 0), elapsed_seconds=5)
    result = resolve_snap(state, "short_pass", clean, 5, LIVE_FOULS["defense_personal_15"])
    assert (result.offense, result.yardline_100, result.down, result.yards_to_go) == ("BUF", 25, 1, 10)


def test_roughing_on_sack_is_enforced_from_previous_spot():
    state = GameState("BUF", "KC", 40, down=2)
    clean = apply_outcome(state, "dropback", TransitionOutcome("sack", -8), elapsed_seconds=5)
    result = resolve_snap(state, "long_pass", clean, 5, LIVE_FOULS["defense_personal_15"])
    assert (result.yardline_100, result.down) == (25, 1)


def test_offensive_dead_ball_foul_keeps_touchdown():
    state = GameState("BUF", "KC", 20)
    clean = apply_outcome(state, "run", TransitionOutcome("offense_td", 20), elapsed_seconds=4)
    assert resolve_snap(state, "run", clean, 4, LIVE_FOULS["offense_personal_15_dead_ball"]) == clean


def test_offense_accepts_defensive_foul_on_pick_six():
    state = GameState("BUF", "KC", 40)
    clean = apply_outcome(state, "dropback", TransitionOutcome("defense_td", -60), elapsed_seconds=8)
    result = resolve_snap(state, "short_pass", clean, 8, LIVE_FOULS["defense_holding_5"])
    assert (result.offense, result.yardline_100, result.down, result.scores) == ("BUF", 35, 1, state.scores)


def test_defensive_personal_foul_on_safety_uses_previous_spot():
    state = GameState("BUF", "KC", 95)
    clean = apply_outcome(state, "dropback", TransitionOutcome("safety", -5), elapsed_seconds=4)
    result = resolve_snap(state, "short_pass", clean, 4, LIVE_FOULS["defense_personal_15"])
    assert (result.offense, result.yardline_100, result.down, result.scores) == ("BUF", 80, 1, state.scores)


def test_offensive_dead_ball_foul_after_first_down_is_first_and_ten():
    # NFL Rule 14-1-2-Item 4: first and 10 after enforcement, not first and 25.
    state = GameState("BUF", "KC", 50, down=3, yards_to_go=5)
    foul = LIVE_FOULS["offense_personal_15_dead_ball"]
    gained = apply_outcome(state, "run", TransitionOutcome("normal", 10), elapsed_seconds=5)
    result = resolve_snap(state, "run", gained, 5, foul)
    assert (result.yardline_100, result.down, result.yards_to_go) == (55, 1, 10)
    short = apply_outcome(state, "run", TransitionOutcome("normal", 2), elapsed_seconds=5)
    result = resolve_snap(state, "run", short, 5, foul)
    assert (result.yardline_100, result.down, result.yards_to_go) == (63, 4, 18)


def test_offensive_foul_in_own_end_zone_is_a_safety():
    state = GameState("BUF", "KC", 97, down=2, quarter=2, seconds_remaining=600)
    for family in ("offense_holding_10", "intentional_grounding"):
        foul = replace(LIVE_FOULS[family], safety=True)
        clean = apply_outcome(state, "run", TransitionOutcome("normal", 2), elapsed_seconds=4)
        result = resolve_snap(state, "short_pass", clean, 4, foul)
        assert result.phase == "free_kick"
        assert result.offense == "BUF"
        assert (result.offense_score, result.defense_score) == (0, 2)
        assert result.seconds_remaining == 596
    with pytest.raises(ValueError, match="safety"):
        replace(LIVE_FOULS["defense_holding_5"], safety=True)


def test_safety_variant_only_near_own_goal_line():
    model = PenaltyModel.load()
    deep = model.live_proba(GameState("BUF", "KC", 98, down=2), "short_pass")
    assert sum(deep.values()) == pytest.approx(1)
    safeties = [foul for foul in deep if foul is not None and foul.safety]
    assert {foul.family for foul in safeties} == {"offense_holding_10", "intentional_grounding"}
    grounding = LIVE_FOULS["intentional_grounding"]
    assert deep[replace(grounding, safety=True)] > deep[grounding]
    midfield = model.live_proba(GameState("BUF", "KC", 50, down=2), "short_pass")
    assert not any(foul is not None and foul.safety for foul in midfield)
