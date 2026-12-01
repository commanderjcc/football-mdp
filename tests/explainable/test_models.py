import json

import joblib
import numpy as np
import pandas as pd
import pytest

from football_transition.explainable.models import DistributionModel


def training():
    return pd.DataFrame({
        "action": ["run"] * 400 + ["punt"] * 20,
        "yardline_100": [5] * 200 + [80] * 200 + [60] * 20,
        "target": ["short"] * 190 + ["long"] * 10 + ["long"] * 190 + ["short"] * 10
                  + ["punt_good"] * 20,
        # Extra columns are ignored, even when they reveal the answer exactly.
        "down": [1] * 420, "score_differential": [100] * 420,
    })


@pytest.mark.parametrize("family", ["prior", "zones", "tree", "spline"])
def test_probabilities_and_fixed_support(family):
    support = {"run": ["short", "long", "unseen"], "punt": ["punt_good", "punt_bad"],
               "spike": ["incomplete"]}
    model = DistributionModel(family, {"min_samples_leaf": 10}).fit(training(), support)
    query = pd.DataFrame({"action": ["run", "punt", "spike"], "yardline_100": [5, 60, 90]})
    p = model.predict_proba(query)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert np.isfinite(p).all()
    for row, action in enumerate(query.action):
        for i, target in enumerate(model.classes_):
            assert (p[row, i] > 0) == (target in support[action])
    assert model.predict_proba(query.iloc[:0]).shape == (0, len(model.classes_))
    # Unobserved action with schema-defined support has an explicit uniform prior.
    assert p[2, list(model.classes_).index("incomplete")] == 1
    json.dumps(model.explain("run", 5), allow_nan=False)


@pytest.mark.parametrize("family", ["zones", "tree", "spline"])
def test_field_position_changes_distribution(family):
    model = DistributionModel(family, {"min_samples_leaf": 10, "strength": 20}).fit(training())
    p = model.predict_proba(pd.DataFrame({"action": ["run", "run"], "yardline_100": [5, 80]}))
    index = list(model.classes_).index("short")
    assert p[0, index] > p[1, index] + 0.3


def test_inference_allowlist_and_serialization(tmp_path):
    model = DistributionModel("spline").fit(training())
    query = training().iloc[:5].copy()
    original = model.predict_proba(query)
    query["down"] = 4
    query["target"] = "target leakage must have no effect"
    query["game_seconds_remaining"] = -999
    np.testing.assert_array_equal(original, model.predict_proba(query))
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    np.testing.assert_array_equal(original, restored.predict_proba(query))
    with pytest.raises(ValueError, match="Unknown actions"):
        restored.predict_proba(pd.DataFrame({"action": ["reverse"], "yardline_100": [40]}))
    with pytest.raises(ValueError, match="between 0 and 100"):
        restored.predict_proba(pd.DataFrame({"action": ["run"], "yardline_100": [np.nan]}))
    with pytest.raises(ValueError, match="outside declared support"):
        DistributionModel().fit(training(), {"run": ["short"], "punt": ["punt_good"]})


def test_binary_spline_explanation_matches_unmixed_odds():
    model = DistributionModel("spline", {"prior_weight": 0.05}).fit(training())
    explanation = model.explain("run", 20)
    item = model.action_models_["run"]
    p = model.predict_proba(pd.DataFrame({"action": ["run"], "yardline_100": [20]}))[0]
    conditional = (p[item["indices"]] - 0.05 * item["prior"]) / 0.95
    by_label = dict(zip(item["labels"], conditional, strict=True))
    for row in explanation["log_odds_before_prior_mixture"]:
        actual = np.log(by_label[row["target"]] / by_label[row["reference_target"]])
        assert row["log_odds"] == pytest.approx(actual)


def test_tree_leaf_counts_are_disjoint_from_partition_sample():
    model = DistributionModel("tree", {"min_samples_leaf": 10}).fit(training())
    item = model.action_models_["run"]
    assert item["partition_n"] + item["calibration_n"] == item["n"]
    assert sum(counts.sum() for counts in item["leaves"].values()) == item["calibration_n"]
    explanation = model.explain("run", 5)
    assert explanation["field_rules"]
    assert explanation["local_count"] < item["n"]


def test_action_portfolio_routes_without_refitting():
    from football_transition.explainable.models import ActionPortfolio

    prior = DistributionModel("prior").fit(training())
    zones = DistributionModel("zones").fit(training())
    portfolio = ActionPortfolio({"run": zones, "punt": prior})
    query = pd.DataFrame({"action": ["run", "punt", "run"], "yardline_100": [5, 60, 80]},
                         index=[10, 10, -2])
    actual = portfolio.predict_proba(query)
    np.testing.assert_array_equal(actual[[0, 2]], zones.predict_proba(query.iloc[[0, 2]]))
    np.testing.assert_array_equal(actual[[1]], prior.predict_proba(query.iloc[[1]]))
    assert portfolio.explain("run", 5)["selected_model"]["family"] == "zones"
    with pytest.raises(ValueError, match="Vocabulary differs"):
        ActionPortfolio({"run": zones, "punt": DistributionModel().fit(training().iloc[:200])})


def physical_training():
    return pd.DataFrame({"action": ["run", "run", "run", "dropback", "field_goal", "extra_point"],
                         "yardline_100": [5, 80, 80, 20, 30, 15],
                         "target": ["offense_td|b09", "normal|b04", "safety|b00", "incomplete|b04",
                                    "kick_missed|b00", "kick_made|b04"]})


def test_physical_conditioning_removes_impossible_outcomes_exactly():
    from football_transition.explainable.data import action_support
    from football_transition.explainable.models import PhysicalModel

    actions = ["run", "dropback", "field_goal", "extra_point"]
    base = DistributionModel("prior").fit(physical_training(), {a: action_support(a) for a in actions})
    model = PhysicalModel(base)
    query = pd.DataFrame({"action": ["run", "dropback", "field_goal", "extra_point"],
                          "yardline_100": [3, 2, 30, 15]})
    raw, actual = base.predict_proba(query), model.predict_proba(query)
    allowed = model.allowed_mask(query)
    np.testing.assert_allclose(actual.sum(axis=1), 1)
    assert (actual[~allowed] == 0).all()
    np.testing.assert_allclose(actual, raw * allowed / (raw * allowed).sum(axis=1, keepdims=True))
    labels = list(model.classes_)
    # At the opponent's three, 5+ yards cannot be a gain or a touchdown.
    assert actual[0, labels.index("offense_td|b09")] == 0
    assert actual[0, labels.index("offense_td|b07")] > 0
    assert actual[1, labels.index("incomplete|b05")] == 0
    assert actual[1, labels.index("incomplete|b04")] > 0
    # A missed FG has enforced field displacement; it is not a no-movement event.
    assert actual[2, labels.index("kick_missed|b00")] > 0
    # Every try outcome, including penalties, uses canonical phase-end zero gain.
    assert actual[3, labels.index("penalty|b05")] == 0
    assert actual[3, labels.index("penalty|b04")] > 0
    explanation = model.explain("run", 3)
    assert explanation["physical_conditioning"]["removed_probability_mass"] > 0
    assert explanation["physical_conditioning"]["normalization_constant"] == pytest.approx(
        (raw * allowed).sum(axis=1)[0])
    json.dumps(explanation, allow_nan=False)


def test_physical_bins_require_integer_overlap_and_correct_scoring_endpoint():
    from football_transition.explainable.data import action_support
    from football_transition.explainable.models import PhysicalModel

    model = PhysicalModel(DistributionModel()).fit(physical_training(),
                                                   {a: action_support(a) for a in physical_training().action.unique()})
    query = pd.DataFrame({"action": ["run", "run"], "yardline_100": [99, 100]})
    mask = model.allowed_mask(query)
    labels = list(model.classes_)
    assert not mask[0, labels.index("normal|b02")]  # [-5,-1): no overlap with [-1,99].
    assert not mask[0, labels.index("normal|b03")]  # -1 reaches own goal line: must be a score.
    assert mask[0, labels.index("safety|b03")]
    assert not mask[0, labels.index("safety|b04")]
    assert not mask[1, labels.index("normal|b03")]
    assert mask[1, labels.index("safety|b04")]
    assert not mask[1, labels.index("normal|b04")]  # Zero gain remains on the own goal line.


@pytest.mark.parametrize("family", ["prior", "zones", "tree", "spline"])
def test_factorized_probabilities_follow_chain_rule_and_fixed_support(family):
    from football_transition.explainable.models import FactorizedModel

    train = pd.DataFrame({"action": ["run"] * 200 + ["punt"] * 20,
                          "yardline_100": [5] * 100 + [70] * 100 + [60] * 20,
                          "target": ["normal|b04"] * 50 + ["offense_td|b09"] * 50
                                    + ["normal|b04"] * 20 + ["normal|b10"] * 80
                                    + ["normal|b15"] * 20})
    support = {"run": [f"{event}|{gain}" for event in ["normal", "offense_td", "safety"]
                        for gain in ["b04", "b09", "b10"]], "punt": ["normal|b04", "normal|b15"]}
    model = FactorizedModel(family, {"min_samples_leaf": 5}).fit(train, support=support)
    query = pd.DataFrame({"action": ["run", "punt", "run"], "yardline_100": [5, 60, 70]},
                         index=[10, 10, -1])
    p = model.predict_proba(query)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    ep = model.event_model.predict_proba(query)
    event = list(model.event_model.classes_).index("normal")
    gain = list(model.gain_model.classes_).index("b04")
    conditional = model.gain_model.predict_proba(pd.DataFrame({"action": ["run::normal"],
                                                               "yardline_100": [5]}))[0, gain]
    joint = list(model.classes_).index("normal|b04")
    assert p[0, joint] == pytest.approx(ep[0, event] * conditional)
    # An entirely unobserved mechanism remains supported through both factors.
    assert p[0, list(model.classes_).index("safety|b09")] > 0
    assert p[1, list(model.classes_).index("safety|b09")] == 0
    assert model.predict_proba(query.iloc[:0]).shape == (0, len(model.classes_))
    json.dumps(model.explain("run", 5), allow_nan=False)
    changed = query.assign(target="answer leakage", event="offense_td", down=4)
    np.testing.assert_array_equal(p, model.predict_proba(changed))


def test_factorized_composes_with_physics_and_serialization(tmp_path):
    from football_transition.explainable.data import action_support
    from football_transition.explainable.models import FactorizedModel, PhysicalModel

    train = physical_training()
    support = {a: action_support(a) for a in train.action.unique()}
    model = PhysicalModel(FactorizedModel("zones")).fit(train, support=support)
    query = train[["action", "yardline_100"]]
    p = model.predict_proba(query)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert (p[~model.allowed_mask(query)] == 0).all()
    path = tmp_path / "factorized.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(p, joblib.load(path).predict_proba(query))
