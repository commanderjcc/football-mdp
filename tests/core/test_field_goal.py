import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from football_transition.core.field_goal import MonotoneFieldGoal


def sample():
    rng = np.random.default_rng(12)
    n = 2000
    distance = rng.uniform(1, 55, n)
    wind = rng.uniform(0, 25, n)
    indoor = rng.integers(0, 2, n)
    probability = expit(4-distance/12-wind/20+indoor/4)
    return pd.DataFrame({"yardline_100": distance, "wind_mph": wind, "temperature_f": rng.uniform(10, 90, n),
                         "roof_indoor": indoor, "made": rng.binomial(1, probability),
                         "game_id": [f"g{i//5}" for i in range(n)], "play_id": np.arange(n)})


@pytest.mark.parametrize("environment", ["none", "roof", "weather", "weather_interaction"])
def test_monotone_distance_and_exact_explanation(environment):
    frame = sample()
    model = MonotoneFieldGoal(environment, 1).fit(frame)
    query = pd.DataFrame({"yardline_100": np.linspace(.1, 99.9, 500), "wind_mph": 20,
                          "temperature_f": 50, "roof_indoor": 0})
    p = model.predict_proba(query)
    assert (np.diff(p) <= 1e-12).all()
    assert ((p > 0)&(p < 1)).all()
    explanation = model.explain(query.iloc[:1])
    assert expit(sum(explanation["log_odds_contributions"].values())) == pytest.approx(p[0])
    assert explanation["converged"]
    json.dumps(explanation, allow_nan=False)


def test_predictor_allowlist_missing_measurements_and_serialization(tmp_path):
    frame = sample()
    model = MonotoneFieldGoal("weather_interaction", 10).fit(frame)
    query = frame.iloc[:3].copy()
    original = model.predict_proba(query)
    query["made"] = 1-query.made
    query["kick_distance"] = 500
    query["down"] = 4
    query["score"] = 200
    query["clock"] = 1
    np.testing.assert_array_equal(model.predict_proba(query), original)
    joblib.dump(model, tmp_path/"model.joblib")
    np.testing.assert_array_equal(joblib.load(tmp_path/"model.joblib").predict_proba(query), original)
    query.loc[query.index[0], "wind_mph"] = np.nan
    with pytest.raises(ValueError, match="no weather imputation"):
        model.predict_proba(query)
    # Roof-only inference does not turn absent indoor measurements into invented weather.
    indoor = frame.iloc[:1].assign(roof_indoor=1, wind_mph=np.nan, temperature_f=np.nan)
    assert MonotoneFieldGoal("roof").fit(frame).predict_proba(indoor)[0] > 0
