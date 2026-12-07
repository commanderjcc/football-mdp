"""Defaults retain the shipped model; allocations preserve anchors and mass."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from football_transition.core.dataset import DEFENSE_WEIGHTS, OFFENSE_WEIGHTS
from football_transition.kernel import conjugate, data

pytest.importorskip("numpyro")

SPEC = importlib.util.spec_from_file_location(
    "prior_sensitivity", Path(__file__).resolve().parents[2] / "scripts/kernel/prior_sensitivity.py"
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def toy_data():
    rng = np.random.default_rng(21)
    n = 200
    df = pd.DataFrame(
        {
            "mechanism": pd.Categorical(np.resize(data.MECHANISMS, n), categories=data.MECHANISMS),
            "event": np.resize(["normal", "incomplete", "sack", "interception", "fumble_lost"], n),
            "gain_i": rng.integers(-10, 21, n),
            "y": rng.integers(1, 100, n),
            "out_of_bounds": rng.random(n) < 0.2,
            "live_label_status": "ok",
            "live_seconds": rng.uniform(1, 15, n),
            "defense_label_source": "imputed_nonprevent",
            "game_id": np.arange(n) // 10,
        }
    )
    df["band"] = data.band_of(df.y)
    for cols in (OFFENSE_WEIGHTS, DEFENSE_WEIGHTS):
        df[list(cols)] = rng.dirichlet(np.ones(4), n)
        df.loc[0, list(cols)] = [1.0, 0.0, 0.0, 0.0]
    return df


def test_defaults_are_byte_identical_to_explicit_shipped_parameters():
    from numpyro import handlers

    from football_transition.kernel.model import as_jax, model

    df = toy_data()
    a = conjugate.fit(df)
    b = conjugate.fit(df, pseudo_multiplier=1.0)
    assert all(v.tobytes() == getattr(b, k).tobytes() for k, v in a.__dict__.items())
    c = as_jax(data.counts(df))
    implicit = handlers.trace(handlers.seed(model, rng_seed=3)).get_trace(c)
    explicit = handlers.trace(handlers.seed(model, rng_seed=3)).get_trace(c, block_scale=1.0, base_scale=2.5)
    for k in implicit:
        assert np.asarray(implicit[k]["value"]).tobytes() == np.asarray(explicit[k]["value"]).tobytes()
    for k, site in implicit.items():
        if k.endswith("_base"):
            assert float(site["fn"].base_dist.base_dist.scale) == 2.5
        elif "_sd_" in k:
            assert float(site["fn"].base_dist.base_dist.scale) == 1.0


def test_allocation_preserves_anchors_and_expected_mass():
    df = toy_data()
    for mode in ("hard", "draw"):
        a = analysis.allocate(df, mode, seed=11)
        b = analysis.allocate(df, mode, seed=11)
        pd.testing.assert_frame_equal(a, b)
        for cols in (OFFENSE_WEIGHTS, DEFENSE_WEIGHTS):
            np.testing.assert_array_equal(a[list(cols)].sum(axis=1), 1)
            np.testing.assert_array_equal(a.loc[0, list(cols)], df.loc[0, list(cols)])
            assert np.isin(a[list(cols)], [0.0, 1.0]).all()
    df.loc[1, "defense_label_source"] = "bdb_chart_or_tracking"
    assert set(analysis.allocate(df, "charted").index) == {0, 1}


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_pseudocount_strength(value):
    with pytest.raises(ValueError):
        conjugate.fit(toy_data(), pseudo_multiplier=value)


def test_pseudocount_changes_strength_but_not_pooled_oob_center():
    df = toy_data()
    low, baseline, high = [conjugate.fit(df, pseudo_multiplier=x) for x in (0.25, 1.0, 4.0)]
    np.testing.assert_allclose((high.oob_a + high.oob_b) - (low.oob_a + low.oob_b), 75.0)
    np.testing.assert_allclose((high.oob_a - baseline.oob_a) / 3, (baseline.oob_a - low.oob_a) / 0.75)


def test_time_scoring_and_turnover_probabilities_are_finite():
    df = toy_data()
    metrics = analysis.component_losses(conjugate.fit(df), df)
    for key, (values, games) in metrics.items():
        assert len(values) == len(games) > 0
        assert np.isfinite(values).all()
        if "coverage" in key:
            assert np.isin(values, [0.0, 1.0]).all()
        else:
            assert (values >= 0).all()


def test_report_load_rejects_stale_fit_cache(tmp_path):
    from types import SimpleNamespace

    dataset = tmp_path / "input"
    dataset.write_bytes(b"original data")
    args = SimpleNamespace(dataset=dataset, cache=tmp_path, imputations=8, warmup=500, samples=500)
    analysis.write_json(
        tmp_path / "shipped.json", {"provenance": analysis.expected_provenance(args, "shipped")}
    )
    np.savez(tmp_path / "shipped.npz", mech_base=np.zeros((2, 4)), MAP__mech_base=np.zeros(4))
    samples, _, _ = analysis.load_fit(args, "shipped")
    assert samples["mech_base"].shape == (2, 4)
    dataset.write_bytes(b"changed data")
    with pytest.raises(ValueError, match="Stale cache shipped"):
        analysis.load_fit(args, "shipped")


def test_headline_keeps_adverse_prior_and_imputation_results():
    r = {
        "fits": {
            n: {"heldout_map": {"2024": {"delta_vs_shipped_ci95": {"mean": -0.1, "lo": -0.12, "hi": -0.08}}}}
            for n in analysis.PRIOR_CONFIGS
        },
        "poster_claims": {
            "run_prevent_advantage_survives": False,
            "deep_explosive_ordering_survives": False,
            "alternatives": {"shipped": {"run_prevent_minus_zone_conversion": [0.01, 0.02, 0.03]}},
        },
        "multiple_imputation": {
            "width_ratios": {"third_and_5": {"run/prevent": 0.8}},
            "conversion_width_ratio_median": 0.8,
        },
    }
    text = analysis.headline(r)
    assert "fails the stability check" in text
    assert text.count("does not survive") == 2
    assert "0.80" in text
    r["poster_claims"]["alternatives"]["shipped"]["run_prevent_minus_zone_conversion"][0] = -0.01
    assert "not established even under the shipped" in analysis.headline(r)


def test_predictive_time_coverage_includes_clipped_atoms():
    from dataclasses import replace

    df = toy_data()
    baseline = conjugate.fit(df)
    for center, observed in ((-100.0, 0.5), (100.0, 30.0)):
        post = replace(baseline, time_mu=np.full((4, conjugate.N_TIME_GROUPS), center))
        df["live_seconds"] = observed
        values = analysis.component_losses(post, df)
        assert (values["live_coverage50"][0] == 1).all()
        assert (values["live_coverage90"][0] == 1).all()
        assert np.max(values["live_crps_seconds"][0]) < 0.01


@pytest.mark.parametrize("yardline", [1, 20, 50, 80, 99])
def test_turnover_scored_endpoint_categories_normalize(yardline):
    # Five-yard return categories, plus defensive TD, partition outcomes even
    # when lower goal-line truncation and upper-goal touchbacks merge bins.
    train = toy_data()
    df = train.iloc[:41].copy()
    df["mechanism"] = pd.Categorical(["interception"] * len(df), categories=data.MECHANISMS)
    df["event"] = "interception"
    df.loc[df.index[-1], "event"] = "defense_td"
    df["gain_i"] = np.r_[data.TURNOVER_EDGES[:-1] + 2, 0]
    df["y"] = yardline
    df["p_run"] = 1.0
    df[list(OFFENSE_WEIGHTS[1:])] = 0.0
    loss = analysis.component_losses(conjugate.fit(train), df)["turnover_log_loss"][0]
    np.testing.assert_allclose(np.exp(-loss).sum(), 1.0, atol=1e-10)


def test_time_crps_grid_agrees_with_adaptive_quadrature():
    from scipy.integrate import quad
    from scipy.stats import t as student_t

    train = toy_data()
    post = conjugate.fit(train)
    df = train.iloc[[1]].copy()
    group = conjugate.time_group(df)[0]
    mu = post.time_mu[:, group]
    scale = np.sqrt(
        post.time_beta[:, group] * (1 + 1 / post.time_kappa[:, group]) / post.time_alpha[:, group]
    )
    nu = 2 * post.time_alpha[:, group]
    w = df[list(OFFENSE_WEIGHTS)].to_numpy()[0]
    observed = df.live_seconds.iloc[0]

    def cdf(seconds):
        return np.sum(w * student_t.cdf(np.log(seconds), nu, loc=mu, scale=scale))

    exact = quad(lambda x: cdf(x) ** 2, 0.5, observed, epsabs=1e-10)[0]
    exact += quad(lambda x: (1 - cdf(x)) ** 2, observed, 30.0, epsabs=1e-10)[0]
    actual = analysis.component_losses(post, df)["live_crps_seconds"][0][0]
    assert actual == pytest.approx(exact, abs=0.00025)


def test_conversion_matches_existing_rules_scored_payoff():
    spec = importlib.util.spec_from_file_location(
        "decision_uncertainty", Path(__file__).resolve().parents[2] / "scripts/kernel/decision_uncertainty.py"
    )
    decision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decision)
    rng = np.random.default_rng(77)
    cells = {
        key: rng.dirichlet(np.ones(n), size=(3, 4, 4, data.N_BANDS))
        for key, n in (("mech", 5), ("gain", data.N_BINS), ("sack", data.SACK_BINS))
    }
    np.testing.assert_allclose(
        analysis.quantities(cells, 65)["conversion"],
        decision.payoff_draws(cells, decision.STATES[0]),
        rtol=1e-14,
    )
