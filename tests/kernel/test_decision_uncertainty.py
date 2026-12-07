"""Analytic games and rules-law overlap for the one-play analysis."""
import importlib.util
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location("decision_uncertainty", Path("scripts/kernel/decision_uncertainty.py"))
analysis = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(analysis)


def test_mixed_equilibrium_and_removed_action():
    a = np.array([[1., 0.], [0., 1.]])
    value, p, q = analysis.solve_game(a)
    np.testing.assert_allclose(value, .5)
    np.testing.assert_allclose(p, [.5, .5])
    np.testing.assert_allclose(q, [.5, .5])
    value, p, q = analysis.solve_game(a[:, 1:])
    assert value == 1
    np.testing.assert_array_equal(p, [0., 1.])
    np.testing.assert_array_equal(q, [1.])


def test_degenerate_game_is_deterministic():
    for _ in range(3):
        value, p, q = analysis.solve_game(np.full((4, 4), .3))
        assert value == .3
        np.testing.assert_array_equal(p, [1, 0, 0, 0])
        np.testing.assert_array_equal(q, [1, 0, 0, 0])


def test_rules_payoff_equals_existing_tail_formula():
    rng = np.random.default_rng(1)
    gain = rng.dirichlet(np.ones(analysis.data.N_BINS), size=(3, 4, 4, 7))
    mech = rng.dirichlet(np.ones(5), size=(3, 4, 4, 7))
    for state in analysis.STATES:
        band = int(analysis.data.band_of(state[2]))
        pmf = analysis.integer_pmf(gain[:, :, :, band], analysis.data.N_BINS)
        expected = mech[:, :, :, band, 0] * pmf[..., state[-1] - analysis.data.GAIN_MIN:].sum(-1)
        np.testing.assert_allclose(analysis.payoff_draws({"mech": mech, "gain": gain}, state), expected)


def test_sensitivities_and_flip_rates():
    a = np.array([[[.1, .2], [.3, .4]], [[.3, .2], [.1, .4]]])
    variants = analysis.scenarios(a, .5)
    np.testing.assert_allclose(variants['prevent_p05'][:, :, 0], [[.11, .11], [.11, .11]])
    np.testing.assert_allclose(variants['deattenuated_bound'], np.clip(
        a.mean(2, keepdims=True) + 2 * (a - a.mean(2, keepdims=True)), 0, 1))
    summary, raw = analysis.analyze(np.repeat(np.array([[[1., 0.], [0., 1.]]]), 4, axis=0))
    assert summary['flip_rate']['support_or_best_response'] == 0
    np.testing.assert_allclose(raw['value'], .5)
