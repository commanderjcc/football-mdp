import numpy as np
import pytest

from football_transition.predictive.exact_yards import GRID
from football_transition.predictive.models import ZERO_BIN
from football_transition.predictive.support_repair import (
    ALPHA_BOUNDS,
    RepairLaw,
    fit_alpha,
    mix_predictions,
)


def test_calibration_is_convex_and_uses_actual_positive_probability():
    d, h = np.array([.8, 0., .7]), np.array([.4, .2, .3])
    alpha, info = fit_alpha(d, h)
    grid = np.linspace(*ALPHA_BOUNDS, 1001)
    losses = [-np.log((1 - a) * d + a * h).mean() for a in grid]
    assert info['chosen_nll'] <= min(losses) + 1e-10
    assert info['baseline_zero_mass'] == 1 and info['completion_zero_mass'] == 0
    assert alpha > 0
    with pytest.raises(ValueError):
        fit_alpha(d, [0, 0, 0])
    alpha, info = fit_alpha([.9, .9], [.1, .1])
    assert alpha == ALPHA_BOUNDS[0] and info['bound_active'] == 'lower'


def test_positive_mixture_repairs_zero_mass_without_a_log_floor():
    d = {'pmf': np.array([[1., 0.]]), 'observed_joint': np.array([0.])}
    h = {'pmf': np.array([[.5, .5]]), 'observed_joint': np.array([.25])}
    p = mix_predictions(d, h, .01)
    assert p['observed_joint'][0] == .0025
    np.testing.assert_allclose(p['pmf'], [[.995, .005]])
    assert -np.log(p['observed_joint'][0]) == pytest.approx(-np.log(.0025))
    with pytest.raises(ValueError):
        mix_predictions(d, h, -1)


def test_repair_preserves_exact_feasibility_and_fixed_endpoints():
    class Donor:
        def conditional(self, action, y, event, b):
            p = np.zeros(len(GRID)); p[105] = 1
            if event == 'offense_touchdown':
                p[:] = 0; p[int(y) + 100] = 1
            return p, {'interpolation_mass': 0., 'pool_backoff': False, 'deterministic': event == 'offense_touchdown'}
    class Completion(Donor):
        def conditional(self, action, y, event, b):
            p, info = super().conditional(action, y, event, b)
            if event == 'advance':
                p[105] = .5; p[106] = .5
            return p, info
    from football_transition.predictive.data import BINS
    b = int(np.searchsorted(BINS[1:-1], 5, side='right'))
    law = RepairLaw(Donor(), Completion(), .01)
    p, _ = law.conditional('run', 50, 'advance', b)
    assert p[105] == .995 and p[106] == .005 and p.sum() == 1
    p, _ = law.conditional('run', 5, 'offense_touchdown', ZERO_BIN)
    assert p[105] == 1
    p, _ = law.conditional('run', 5, 'offense_touchdown', ZERO_BIN + 1)
    assert p.sum() == 0
    with pytest.raises(ValueError):
        law.conditional('run', 50, 'interception', b)
    with pytest.raises(ValueError):
        law.conditional('run', 50, 'penalty', b)
    with pytest.raises(ValueError):
        RepairLaw(Donor(), Completion(), 0)


def test_support_check_rejects_any_impossible_completion_mass():
    class Bad:
        def conditional(self, action, y, event, b):
            p = np.ones(len(GRID)) / len(GRID)
            return p, {'interpolation_mass': 0., 'pool_backoff': False, 'deterministic': False}
    with pytest.raises(ValueError, match='impossible'):
        RepairLaw(Bad(), Bad(), .01).conditional('run', 50, 'advance', 10)
