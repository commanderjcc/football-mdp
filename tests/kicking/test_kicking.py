import json
from datetime import date

import pandas as pd
import pytest

from football_transition.kicking import FieldGoalModel
from football_transition.kicking.model import FieldGoalCurve
from football_transition.kicking.train import prepare_attempts
from football_transition.mdp_optimized.weather.nflverse_game_weather import GameWeather


def test_bundled_model_uses_distance_weather_and_known_kicker_history():
    model = FieldGoalModel.load()
    day = date(2025, 9, 7)
    sheltered = GameWeather("sheltered")
    exposed = GameWeather("exposed", temperature_f=40, wind_mph=20, rain_reported=True)
    known_kicker = max(model.kicker_offsets, key=model.kicker_offsets.__getitem__)

    population = model.predict_proba(52, game_date=day, weather=exposed)
    assert 0 < population < 1
    assert model.predict_proba(42, game_date=day, weather=exposed) > population
    assert model.predict_proba(52, game_date=day, weather=sheltered) > population
    assert model.predict_proba(52, game_date=day, weather=exposed, intended_kicker_id=known_kicker) > population
    assert model.predict_proba(52, game_date=day, weather=exposed, intended_kicker_id="unknown") == population
    assert model.predict_proba(52, game_date=day, weather=GameWeather("sheltered", wind_mph=99)) == (
        model.predict_proba(52, game_date=day, weather=sheltered)
    )
    with pytest.raises(ValueError, match="must follow"):
        model.predict_proba(52, game_date=model.history_through)


def test_attempt_cohort_counts_blocks_and_excludes_nullified_and_special_kicks():
    common = {
        "game_id": "game", "game_date": "2024-10-01", "play_type": "field_goal", "yardline_100": 34,
        "penalty": 0, "play_deleted": 0, "desc": "", "kicker_player_id": None, "roof": "outdoors",
        "temp": 42, "wind": 13, "weather": "Rain", "qtr": 2.0, "quarter_seconds_remaining": 60.0,
    }
    raw = pd.DataFrame([
        dict(common, play_id=1, field_goal_result="made"),
        dict(common, play_id=2, field_goal_result="blocked"),
        dict(common, play_id=3, field_goal_result="missed", play_deleted=1),
        dict(common, play_id=4, field_goal_result="made", play_type="no_play", penalty=1),
        dict(common, play_id=5, field_goal_result="made", desc="Fair Catch Kick"),
        dict(common, play_id=6, field_goal_result="made", play_type="extra_point"),
        dict(common, play_id=7, field_goal_result="made", penalty=1, desc="GOOD. Penalty enforced between downs."),
        dict(common, play_id=8, field_goal_result="blocked", penalty=1, desc="BLOCKED. Penalty on the return."),
    ])
    attempts = prepare_attempts(raw)
    assert attempts.play_id.tolist() == [1, 2, 7, 8]
    assert attempts.made.tolist() == [1, 0, 1, 0]
    assert attempts.precipitation_reported.tolist() == [1.0, 1.0, 1.0, 1.0]
    assert attempts.late_first_half.tolist() == [0.5, 0.5, 0.5, 0.5]
    assert attempts.late_regulation.eq(0).all()


def test_bundled_model_uses_the_presnap_game_clock():
    model = FieldGoalModel.load()
    day = date(2025, 9, 7)
    neutral = model.predict_proba(52, game_date=day)
    assert model.predict_proba(52, game_date=day, quarter=3, quarter_seconds_remaining=900) == neutral
    assert model.predict_proba(52, game_date=day, quarter=4, quarter_seconds_remaining=8) != neutral
    assert model.predict_proba(52, game_date=day, quarter=5, quarter_seconds_remaining=8) != neutral
    with pytest.raises(ValueError, match="Supply both"):
        model.predict_proba(52, game_date=day, quarter=4)
    with pytest.raises(ValueError, match="between 0 and 900"):
        model.predict_proba(52, game_date=day, quarter=4, quarter_seconds_remaining=901)


def test_version_one_artifact_loads_without_clock_adjustments(tmp_path):
    path = tmp_path / "legacy.json"
    terms = FieldGoalCurve(include_clock=False).term_names
    path.write_text(json.dumps({
        "schema_version": 1,
        "history_through": "2025-02-09",
        "coefficients": dict.fromkeys(terms, 0.0),
        "kicker_offsets": {},
    }), encoding="utf-8")
    model = FieldGoalModel.load(path)
    assert model.predict_proba(52, game_date=date(2025, 9, 7), quarter=4, quarter_seconds_remaining=8) == 0.5


def test_direct_construction_with_legacy_coefficients():
    coefficients = (1.2, -1.0, 0.0, 0.0, 0.0, 0.2, -0.2, 0.05, -0.1)
    model = FieldGoalModel(date(2025, 2, 9), coefficients, {})
    day = date(2025, 9, 7)
    original = model.predict_proba(52, game_date=day)
    assert original == pytest.approx(0.425557483188341)
    assert model.predict_proba(52, game_date=day, quarter=4, quarter_seconds_remaining=8) == original
