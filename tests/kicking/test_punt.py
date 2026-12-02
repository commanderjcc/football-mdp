from datetime import date

import numpy as np
import pandas as pd
import pytest

from football_transition.kicking import PuntModel, PuntTransition
from football_transition.kicking.punt_train import COLUMNS, fit, prepare_punts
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
    touchback = PuntTransition("touchback", "receiving", 80)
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
