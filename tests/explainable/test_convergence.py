import json

import numpy as np
import pandas as pd
import pytest

from football_transition.explainable.convergence import (
    aggregate,
    fit_budget,
    objective_gradient,
    probability_stability,
)


def test_weighted_grouping_preserves_regularized_objective_and_gradient():
    rng = np.random.default_rng(3)
    design = rng.normal(size=(5, 4))
    y = np.array([0, 1, 2, 0, 1])
    weights = np.array([1, 5, 3, 2, 7])
    coef, intercept = rng.normal(size=(3, 4)), rng.normal(size=3)
    result = objective_gradient(design, y, weights, coef, intercept, 10)
    expanded = objective_gradient(np.repeat(design, weights, axis=0), np.repeat(y, weights),
                                  np.ones(weights.sum()), coef, intercept, 10)
    for actual, expected in zip(result[:3], expanded[:3], strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-14)
    epsilon = 1e-6
    for row, col in [(0, 0), (1, 3), (2, 1)]:
        plus, minus = coef.copy(), coef.copy()
        plus[row, col] += epsilon
        minus[row, col] -= epsilon
        fd = (objective_gradient(design, y, weights, plus, intercept, 10)[0]
              -objective_gradient(design, y, weights, minus, intercept, 10)[0])/(2*epsilon)
        assert fd == pytest.approx(result[1][row, col], abs=1e-8)
    plus, minus = intercept.copy(), intercept.copy()
    plus[1] += epsilon
    minus[1] -= epsilon
    fd = (objective_gradient(design, y, weights, coef, plus, 10)[0]
          -objective_gradient(design, y, weights, coef, minus, 10)[0])/(2*epsilon)
    assert fd == pytest.approx(result[2][1], abs=1e-8)


def training():
    rng = np.random.default_rng(17)
    fields = rng.integers(1, 100, 1500)
    target = np.array(["normal|b04", "normal|b10", "incomplete|b04"])[rng.integers(0, 3, len(fields))]
    return pd.DataFrame({"action": "dropback", "yardline_100": fields, "target": target})


def test_same_regularization_continuation_and_probability_diagnostics():
    frame = training()
    support = {"dropback": sorted(frame.target.unique())}
    low, first = fit_budget(frame, support, max_iter=3)
    high, second = fit_budget(frame, support, start=low, max_iter=100)
    assert second["diagnostics"]["objective"] <= first["diagnostics"]["objective"]+1e-12
    assert low.base.config["C"] == high.base.config["C"] == 10
    np.testing.assert_array_equal(low.base.action_models_["dropback"]["spline"].bsplines_[0].t,
                                  high.base.action_models_["dropback"]["spline"].bsplines_[0].t)
    assert first["hit_budget"]
    assert first["warnings"]
    query = pd.DataFrame({"action": "dropback", "yardline_100": [20, 50, 70]})
    stability = probability_stability(low, high, query)
    assert 0 <= stability["mean_total_variation"] <= stability["max_total_variation"] <= 1
    assert probability_stability(high, high, query)["max_total_variation"] == 0
    json.dumps(second, allow_nan=False)
    before = high.predict_proba(query)
    query["down"] = 4
    query["clock"] = 1
    query["target"] = "leak"
    np.testing.assert_array_equal(high.predict_proba(query), before)


def test_grouping_drops_no_plays_and_rejects_wrong_action():
    frame = training()
    _, y, weights = aggregate(frame, sorted(frame.target.unique()))
    assert len(weights) == len(y) and weights.sum() == len(frame)
    frame["action"] = "run"
    with pytest.raises(ValueError, match="dropback-only"):
        aggregate(frame, sorted(frame.target.unique()))
