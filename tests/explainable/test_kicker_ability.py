import json

import joblib
import numpy as np
import pandas as pd
import pytest

from football_transition.explainable.field_goal import MonotoneFieldGoal
from football_transition.explainable.kicker_ability import HistoricalKickerModel


def training():
    return pd.DataFrame({"game_id": [f"g{i//4}" for i in range(80)], "play_id": np.arange(80),
                         "game_date": "2019-01-01", "yardline_100": np.tile([10., 25., 35., 40.], 20),
                         "made": [1]*38+[0]*2+[0]*20+[1]*20, "kicker_player_id": ["good"]*40+["other"]*40})


def model(precision=4):
    history = training()
    return HistoricalKickerModel(MonotoneFieldGoal().fit(history), history, precision)


def test_intended_actor_required_and_new_actor_population_fallback():
    m = model()
    snapshot = m.snapshot("2020-01-01")
    query = pd.DataFrame({"yardline_100": [30.], "kicker_player_id": ["good"], "made": [1], "clock": [0]})
    base = m.population.predict_proba(query)
    np.testing.assert_array_equal(snapshot.predict_proba(query), base)
    np.testing.assert_array_equal(snapshot.predict_proba(query, intended_kicker_ids=[None]), base)
    np.testing.assert_array_equal(snapshot.predict_proba(query, intended_kicker_ids=["brand-new"]), base)
    assert snapshot.predict_proba(query, intended_kicker_ids=["good"])[0] > base[0]
    assert snapshot.lookup("brand-new").n == 0
    assert snapshot.explain(30, intended_kicker_id="good")["history_attempts"] == 40
    json.dumps(snapshot.explain(30, intended_kicker_id="brand-new"), allow_nan=False)


def test_current_game_future_outcomes_and_future_totals_never_affect_snapshot():
    m = model()
    before = m.snapshot("2020-01-01")
    future = training().iloc[:2].assign(game_id="future", game_date="2020-01-01", made=0)
    combined = pd.concat([m.history, future], ignore_index=True)
    combined = pd.concat([combined, future.assign(game_id="later", game_date="2021-01-01", made=1)], ignore_index=True)
    after = m.snapshot("2020-01-01", combined)
    assert before.lookup("good") == after.lookup("good")
    assert after.lookup("good").last_history_date == "2019-01-01"
    with pytest.raises(ValueError, match="earlier game dates"):
        m.snapshot("2019-01-01")


def test_entire_game_and_same_date_frozen_before_online_update():
    m = model()
    future = pd.DataFrame({"game_id": ["a", "a", "b", "c"], "play_id": [1, 2, 1, 1],
                           "game_date": ["2020-01-01"]*3+["2020-01-02"], "yardline_100": [30.]*4,
                           "kicker_player_id": ["good"]*4, "made": [1, 1, 1, 1]})
    scores, _ = m.forecast_games(future)
    assert scores.kicker_offset.iloc[:3].nunique() == 1
    assert scores.prior_kicker_attempts.tolist() == [40, 40, 40, 43]
    changed = future.copy()
    changed.loc[:2, "made"] = 0
    other, _ = m.forecast_games(changed)
    np.testing.assert_array_equal(scores.probability.iloc[:3], other.probability.iloc[:3])
    assert scores.probability.iloc[3] != other.probability.iloc[3]
    changed = future.copy()
    changed.loc[3, "made"] = 0
    last_changed, _ = m.forecast_games(changed)
    np.testing.assert_array_equal(scores.probability, last_changed.probability)
    assert len(m.history) == 80


def test_shrinkage_monotonicity_and_serialization(tmp_path):
    weak, strong = model(4).snapshot("2020-01-01"), model(16).snapshot("2020-01-01")
    assert abs(strong.lookup("good").mean) < abs(weak.lookup("good").mean)
    query = pd.DataFrame({"yardline_100": np.linspace(.1, 99.9, 200)})
    p = weak.predict_proba(query, intended_kicker_ids=["good"]*len(query))
    assert (np.diff(p) <= 1e-12).all()
    joblib.dump(weak, tmp_path/"snapshot.joblib")
    restored = joblib.load(tmp_path/"snapshot.joblib")
    np.testing.assert_array_equal(p, restored.predict_proba(query, intended_kicker_ids=["good"]*len(query)))
    with pytest.raises(ValueError, match="one intended kicker"):
        restored.predict_proba(query, intended_kicker_ids=["good"])
