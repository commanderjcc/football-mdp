import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from football_transition.explainable.field_goal import MonotoneFieldGoal
from football_transition.explainable.field_goal_experiments import FOLDS, evaluate, grid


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


def test_proper_binary_scores_and_declared_matching_controls():
    frame = sample()
    model = MonotoneFieldGoal().fit(frame)
    m, scores = evaluate(model, frame)
    p = model.predict_proba(frame)
    expected = -(frame.made*np.log(p)+(1-frame.made)*np.log1p(-p)).mean()
    assert m["nll"] == pytest.approx(expected)
    assert m["brier"] == pytest.approx(((p-frame.made)**2).mean())
    assert len(scores) == len(frame)
    assert sum(r["n"] for r in m["reliability"]) == len(frame)
    assert m["misses"] == (1-frame.made).sum()
    for fold in FOLDS:
        assert max(fold["train"]) < min(fold["validation"]) <= 2024
    specs = grid()
    for spec in specs:
        assert any(c["cohort"] == spec["cohort"] and c["penalty"] == spec["penalty"]
                   and c["environment"] == "none" for c in specs)


def test_data_cohorts_exclude_blocks_free_kicks_and_never_impute_weather(tmp_path, monkeypatch):
    import football_transition.explainable.field_goal as module
    from football_transition.explainable.tracking import digest, write_json

    monkeypatch.setattr(module, "YEARS", (2024,))
    raw = tmp_path/"data/explainable/raw"
    raw.mkdir(parents=True)
    frame = pd.DataFrame({"season": [2024]*6, "game_id": ["fixture"]*6, "play_id": range(6),
                          "play_type": ["field_goal"]*6, "yardline_100": [30]*6,
                          "kick_distance": [48]*6,
                          "field_goal_result": ["made", "missed", "made", "blocked", "made", "made"],
                          "roof": ["outdoors", "dome", "outdoors", "outdoors", "outdoors", "outdoors"],
                          "wind": [10, np.nan, np.nan, 10, 10, 10], "temp": [50, np.nan, np.nan, 50, 50, 50],
                          "weather": ["source fixture"]*6, "penalty": [0, 0, 0, 0, 0, 1],
                          "desc": ["ordinary", "ordinary", "ordinary", "blocked", "Fair-Catch Kick", "penalty"],
                          "play_deleted": [0]*6, "posteam": ["A"]*6})
    source = raw/"play_by_play_2024.parquet"
    frame.to_parquet(source)
    write_json(source.with_suffix(".provenance.json"), {"sha256": digest(source), "url": "fixture"})
    output = tmp_path/"data/explainable/field_goal"
    output.mkdir()
    dictionary = output/"dictionary_pbp.html"
    dictionary.write_text("fixture")
    write_json(dictionary.with_suffix(".provenance.json"), {"sha256": digest(dictionary), "url": "fixture"})
    prepared, manifest, audit = module.prepare_field_goals(tmp_path)
    assert prepared.play_id.tolist() == [0, 1, 2]
    assert prepared.roof_cohort.sum() == 3
    assert prepared.weather_cohort.sum() == 1
    assert prepared.wind_mph.isna().sum() == 2
    assert audit["seasons"]["2024"]["blocked_raw"] == 1
    assert len(manifest["files"]) == 3
    assert audit["seasons"]["2024"]["row_disposition"]["fair_catch_free_kick_distinct_action"] == 1
