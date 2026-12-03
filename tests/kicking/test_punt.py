from datetime import date

import numpy as np
import pandas as pd
import pytest

from football_transition.kicking import PuntModel, PuntTransition
from football_transition.kicking.punt_train import COLUMNS, evaluate, fit, prepare_punts
from football_transition.mdp_optimized.weather.nflverse_game_weather import GameWeather


def play(play_id, **changes):
    row = dict.fromkeys(COLUMNS, 0)
    row.update(game_id="g", season=2023, game_date="2023-10-01", play_id=play_id, order_sequence=play_id,
               play_type="punt", yardline_100=60, posteam="A", defteam="B", game_half="Half1",
               desc="Punts", punter_player_id="p", roof="outdoors", temp=60, wind=10, weather="Clear")
    row.update(changes)
    return row


def test_preparation_recovers_muffs_and_blocks_and_never_crosses_half():
    rows = [
        play(1, touchback=1), play(2, play_type="run", posteam="B", defteam="A", yardline_100=80),
        play(3, desc="Receiver MUFFS catch. Recovered by A"),
        play(4, play_type="run", yardline_100=12),
        play(5, desc="Receiver MUFFS catch. Recovered by B"),
        play(6, play_type="run", posteam="B", defteam="A", yardline_100=92),
        play(7, punt_blocked=1), play(8, play_type="run", yardline_100=65),
        play(9, penalty=1), play(10, play_type="no_play"),
        play(11, touchdown=1, td_team="B", defteam_score_post=6),
        play(12, safety=1, defteam_score_post=2),
        play(13), play(14, play_type="run", game_half="Half2"),
        play(15, play_deleted=1), play(16, play_type="run"),
    ]
    frame, audit = prepare_punts(pd.DataFrame(rows))
    assert frame.play_id.tolist() == [1, 3, 5, 7, 11, 12]
    assert frame.outcome.tolist() == ["touchback", "muff", "muff", "blocked", "return", "return"]
    assert frame.possession.tolist() == ["receiving", "kicking", "receiving", "kicking",
                                         "receiving", "receiving"]
    assert frame.spot.iloc[0] == 80
    assert frame.net.iloc[1] == 48
    assert frame.clock_stopped.iloc[1] is None  # Same-team recovery without crossing evidence.
    assert frame.points.tolist() == [0, 0, 0, 0, -6, -2]
    assert audit["included"] == 6


def test_donor_law_normalization_touchback_spot_history_weather_and_sampling():
    rows = [play(1, touchback=1, punter_player_id="a", roof="closed"),
            play(2, play_type="run", posteam="B", defteam="A", yardline_100=80),
            play(3, desc="MUFFS catch", punter_player_id="b", wind=25, temp=30),
            play(4, play_type="run", yardline_100=10)]
    frame, _ = prepare_punts(pd.DataFrame(rows))
    model = fit(frame, use_weather=False)
    kwargs = {"game_date": date(2024, 1, 1)}
    law = model.predict_proba(60, **kwargs)
    touchback = PuntTransition("touchback", "receiving", 80, clock_running=False)
    assert sum(law.values()) == pytest.approx(1)
    assert law[touchback] == pytest.approx(0.5)
    assert all(0 <= p <= 1 for p in law.values())
    assert model.predict_proba(60, intended_punter_id="unknown", **kwargs) == law
    assert model.predict_proba(60, intended_punter_id="a", **kwargs)[touchback] > law[touchback]
    weather_model = fit(frame)
    assert weather_model.predict_proba(60, weather=GameWeather("sheltered"), **kwargs)[touchback] > (
        weather_model.predict_proba(60, **kwargs)[touchback])
    shifted = model.predict_proba(70, **kwargs)
    conditional_mean = lambda d: sum(s.yardline_100 * p for s, p in d.items() if s.outcome == "muff") / sum(
        p for s, p in d.items() if s.outcome == "muff")
    assert conditional_mean(shifted) - conditional_mean(law) == pytest.approx(10, abs=0.01)
    first = model.sample(60, rng=np.random.default_rng(42), **kwargs)
    assert first == model.sample(60, rng=np.random.default_rng(42), **kwargs)
    assert first in law
    with pytest.raises(ValueError, match="must follow"):
        model.predict_proba(60, game_date=model.history_through)
    for position in [0, 100, float("nan")]:
        with pytest.raises(ValueError, match="yardline_100"):
            model.predict_proba(position, **kwargs)


def test_bundled_snapshot_produces_joint_muff_and_scoring_states():
    model = PuntModel.load()
    law = model.predict_proba(65, game_date=date(2025, 9, 7),
                              weather=GameWeather("exposed", temperature_f=40, wind_mph=18))
    assert sum(law.values()) == pytest.approx(1)
    assert {s.possession for s in law if s.outcome == "muff"} == {"kicking", "receiving"}
    assert any(s.points == -6 and s.yardline_100 is None for s in law)
    assert any(s.game_clock_seconds is not None and s.clock_running is False for s in law)
    assert all(s.game_clock_seconds is None and s.requires_timing_resolution for s in law if s.outcome == "blocked")
    assert all(s.yardline_100 == 80 for s in law if s.outcome == "touchback")


def test_next_possession_uses_nfl_sequence_instead_of_play_id():
    rows = [play(30, order_sequence=1),
            play(10, order_sequence=2, play_type="run", posteam="B", defteam="A", yardline_100=90),
            play(40, order_sequence=3, play_type="run", yardline_100=20)]
    prepared, _ = prepare_punts(pd.DataFrame(rows))
    assert prepared.possession.tolist() == ["receiving"]
    assert prepared.spot.tolist() == [90]


def test_reversed_punts_use_final_ruling_and_actual_recovery_spot():
    rows = [
        play(1, touchback=1, desc="Punts to end zone, Touchback. The play was REVERSED. "
             "Punts to B 20. Receiver MUFFS catch, RECOVERED by A at B 10."),
        play(2, play_type="run", yardline_100=10),
        play(3, touchback=1, punt_downed=1, desc="Punts, Touchback. The play was REVERSED. "
             "Punts to B 2, downed by A."),
        play(4, play_type="run", posteam="B", defteam="A", yardline_100=98),
        play(5, punt_downed=1, desc="Receiver MUFFS catch. The play was REVERSED. "
             "Punts to B 25, downed by A."),
        play(6, play_type="run", posteam="B", defteam="A", yardline_100=75),
        play(7, touchdown=1, desc="Returned, TOUCHDOWN. The play was REVERSED. "
             "Punts to B 12. Returned out of bounds at A 35."),
        play(8, play_type="run", posteam="B", defteam="A", yardline_100=35),
    ]
    frame, _ = prepare_punts(pd.DataFrame(rows))
    assert frame.outcome.tolist() == ["muff", "downed", "downed", "return"]
    assert frame.spot.tolist() == [10, 98, 75, 35]
    assert frame.possession.tolist() == ["kicking", "receiving", "receiving", "receiving"]
    assert frame.points.tolist() == [0, 0, 0, 0]


def test_clock_labels_use_stopped_game_clock_and_quarantine_ambiguous_readings():
    rows = [
        play(1, qtr=1, quarter_seconds_remaining=600, kick_distance=45),
        play(2, play_type="run", qtr=1, quarter_seconds_remaining=593,
             posteam="B", defteam="A", yardline_100=80),
        play(3, qtr=1, quarter_seconds_remaining=500, kick_distance=45, replay_or_challenge=1),
        play(4, play_type="run", qtr=1, quarter_seconds_remaining=492),
        play(5, qtr=1, quarter_seconds_remaining=400, kick_distance=0, punt_blocked=1),
        play(6, play_type="run", qtr=1, quarter_seconds_remaining=390),
        play(7, qtr=1, quarter_seconds_remaining=5, kick_distance=45),
        play(8, play_type="run", qtr=2, quarter_seconds_remaining=900),
        play(9, qtr=2, quarter_seconds_remaining=60, kick_distance=45),
        play(10, play_type="run", qtr=2, quarter_seconds_remaining=0),
    ]
    frame, audit = prepare_punts(pd.DataFrame(rows))
    assert frame.game_clock_seconds.iloc[0] == 7
    assert frame.game_clock_seconds.iloc[1:].isna().all()
    assert audit["qualified_clock_labels"] == 1


def test_joint_clock_distribution_preserves_outcome_and_clamps_period_end():
    rows = []
    for i in range(24):
        # Returns consume more clock than touchbacks in this training fixture.
        touchback, seconds = (1, 7) if i < 12 else (0, 14)
        rows.extend([
            play(2*i+1, qtr=1, quarter_seconds_remaining=600, kick_distance=45, touchback=touchback),
            play(2*i+2, play_type="run", qtr=1, quarter_seconds_remaining=600-seconds,
                 posteam="B", defteam="A", yardline_100=80),
        ])
    frame, _ = prepare_punts(pd.DataFrame(rows))
    model = fit(frame)
    kwargs = {"game_date": date(2024, 1, 1)}
    law = model.predict_proba(60, **kwargs)
    assert sum(law.values()) == pytest.approx(1)
    assert all(not s.requires_timing_resolution and s.clock_running is False for s in law)
    for event, expected in [("touchback", 7), ("return", 14)]:
        mass = sum(p for s, p in law.items() if s.outcome == event)
        mean = sum(s.game_clock_seconds*p for s, p in law.items() if s.outcome == event) / mass
        assert mean == pytest.approx(expected, abs=0.01)
    marginal = model.predict_proba(60, include_clock=False, **kwargs)
    for physical, probability in marginal.items():
        assert sum(p for s, p in law.items() if (s.outcome, s.possession, s.yardline_100, s.points) == (
            physical.outcome, physical.possession, physical.yardline_100, physical.points)) == pytest.approx(probability)
    near_end = model.predict_proba(60, quarter_seconds_remaining=1, **kwargs)
    assert sum(near_end.values()) == pytest.approx(1)
    assert all(s.game_clock_seconds == 1 and s.quarter_seconds_remaining == 0 and s.period_ended for s in near_end)
    drawn = model.sample(60, quarter_seconds_remaining=5, rng=np.random.default_rng(7), **kwargs)
    assert drawn.quarter_seconds_remaining == 5 - drawn.game_clock_seconds
    for invalid in [0, -1, 901, 2.5, True]:
        with pytest.raises(ValueError, match="quarter_seconds_remaining"):
            model.predict_proba(60, quarter_seconds_remaining=invalid, **kwargs)


def test_presnap_clock_context_changes_punt_law_without_changing_clock_contract():
    rows = [
        play(1, qtr=2, quarter_seconds_remaining=60, kick_distance=45, touchback=1),
        play(2, play_type="run", qtr=2, quarter_seconds_remaining=53,
             posteam="B", defteam="A", yardline_100=80),
        play(3, qtr=3, quarter_seconds_remaining=600, kick_distance=45, desc="Receiver MUFFS catch"),
        play(4, play_type="run", qtr=3, quarter_seconds_remaining=590, yardline_100=10),
    ]
    frame, _ = prepare_punts(pd.DataFrame(rows))
    model = fit(frame)
    kwargs = {"game_date": date(2024, 1, 1), "include_clock": False}
    touchback = PuntTransition("touchback", "receiving", 80, clock_running=False)
    late_half = model.predict_proba(60, quarter=2, quarter_seconds_remaining=60, **kwargs)
    third_quarter = model.predict_proba(60, quarter=3, quarter_seconds_remaining=600, **kwargs)
    assert late_half[touchback] > third_quarter[touchback]
    model.use_clock_context = False
    assert model.predict_proba(60, quarter=2, quarter_seconds_remaining=60, **kwargs) == (
        model.predict_proba(60, quarter=3, quarter_seconds_remaining=600, **kwargs))
    with pytest.raises(ValueError, match="Supply both"):
        model.predict_proba(60, quarter=2, **kwargs)


def test_blocked_muff_keeps_unknown_timing_separate_from_qualified_muffs():
    rows = []
    for i in range(11):
        rows.extend([
            play(2*i+1, desc="Receiver MUFFS catch", punt_blocked=int(i == 10),
                 qtr=1, quarter_seconds_remaining=600, kick_distance=45),
            play(2*i+2, play_type="run", qtr=1, quarter_seconds_remaining=593,
                 posteam="B", defteam="A", yardline_100=80),
        ])
    frame, _ = prepare_punts(pd.DataFrame(rows))
    law = fit(frame).predict_proba(60, game_date=date(2024, 1, 1))
    assert all(s.outcome == "muff" for s in law)
    unknown_mass = sum(p for s, p in law.items() if s.requires_timing_resolution)
    assert unknown_mass == pytest.approx(1 / 11)


def test_timing_evaluation_matches_public_period_clamping():
    rows = []
    for i in range(10):
        rows.extend([
            play(2*i+1, qtr=1, quarter_seconds_remaining=600, kick_distance=45, touchback=1),
            play(2*i+2, play_type="run", qtr=1, quarter_seconds_remaining=593,
                 posteam="B", defteam="A", yardline_100=80),
        ])
    frame, _ = prepare_punts(pd.DataFrame(rows))
    model = fit(frame)
    holdout = frame.iloc[[0]].copy()
    holdout["game_date"] = date(2024, 1, 1)
    holdout["quarter_seconds_remaining"] = 1
    holdout["game_clock_seconds"] = 1
    metrics, _ = evaluate(model, holdout)
    public = model.predict_proba(60, game_date=date(2024, 1, 1), quarter=1, quarter_seconds_remaining=1)
    expected = sum(s.game_clock_seconds*p for s, p in public.items())
    assert metrics["timing"]["mean_predicted_seconds"] == pytest.approx(expected)
    assert metrics["timing"]["mean_absolute_error_seconds"] == pytest.approx(0)
