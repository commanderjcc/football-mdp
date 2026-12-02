"""Support-preserving exact endpoint mixtures; no score clipping or donor-mark grafting."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .data import ALLOWED, FIXED_ZERO
from .exact_yards import GRID, legal_yards
from .exact_yards_portfolio import ExactYardPortfolio
from .models import N_BINS, ZERO_BIN

ALPHA_BOUNDS = (.001, .25)
FIXED_ALPHA = .01
KINDS = ('donor_exact', 'hierarchical_control', 'fixed_repair', 'calibrated_repair')
THRESHOLDS = (-10, 0, 5, 6, 8, 10, 12, 20, 25, 40)


def mix_predictions(donor, completion, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError('Invalid mixture coefficient')
    return {key: (1 - alpha) * donor[key] + alpha * completion[key] for key in donor}


def fit_alpha(donor_mass, completion_mass):
    """Convex joint-log-score optimum on the earlier calibration rows only."""
    d, h = np.asarray(donor_mass, dtype=float), np.asarray(completion_mass, dtype=float)
    if (d.shape != h.shape or d.ndim != 1 or not len(d) or not np.isfinite(d).all()
            or not np.isfinite(h).all() or np.any(d < 0) or np.any(h <= 0)):
        raise ValueError('Calibration completion must assign every observed legal label positive mass')
    lo, hi = ALPHA_BOUNDS
    def derivative(alpha):
        return float(-np.mean((h - d) / ((1 - alpha) * d + alpha * h)))
    if derivative(lo) >= 0:
        alpha = lo
    elif derivative(hi) <= 0:
        alpha = hi
    else:
        alpha = float(brentq(derivative, lo, hi, xtol=1e-12))
    def nll(a):
        return float(-np.log((1 - a) * d + a * h).mean())
    return alpha, {'method': 'bounded convex NLL derivative root, brentq xtol1e-12',
                   'bounds': list(ALPHA_BOUNDS), 'alpha': alpha, 'rows': len(d),
                   'baseline_zero_mass': int((d == 0).sum()), 'completion_zero_mass': int((h == 0).sum()),
                   'bound_active': 'lower' if alpha == lo else ('upper' if alpha == hi else None),
                   'derivative_at_bounds': [derivative(lo), derivative(hi)], 'chosen_nll': nll(alpha),
                   'fixed_1percent_nll': nll(FIXED_ALPHA), 'lower_nll': nll(lo), 'upper_nll': nll(hi)}


class RepairLaw:
    def __init__(self, donor, completion, alpha):
        if not 0 < alpha <= 1:
            raise ValueError('Support repair requires positive completion mass')
        self.donor, self.completion, self.alpha = donor, completion, float(alpha)
        self.cache = {}

    def conditional(self, action, y, event, b):
        if action not in ('run', 'dropback') or event not in ALLOWED[action] or event == 'penalty':
            raise ValueError('Outside clean run/dropback mechanism support')
        if not np.isfinite(y) or y != round(y) or not 1 <= y <= 99 or not 0 <= b < N_BINS:
            raise ValueError('Integer field/bin support required')
        if event in FIXED_ZERO and b != ZERO_BIN:
            return np.zeros(len(GRID)), {'interpolation_mass': 0., 'pool_backoff': False, 'deterministic': False}
        key = action, int(y), event, int(b)
        if key not in self.cache:
            d, info = self.donor.conditional(action, y, event, b)
            h, _ = self.completion.conditional(action, y, event, b)
            p = (1 - self.alpha) * d + self.alpha * h
            if event not in FIXED_ZERO:
                legal = legal_yards(y, b)
                if np.any(p[~legal] != 0) or (legal.any() and np.any(p[legal] <= 0)):
                    raise ValueError('Repair lost feasible support or introduced impossible mass')
            self.cache[key] = p, {'interpolation_mass': (1 - self.alpha) * info['interpolation_mass'],
                                  'pool_backoff': (1 - self.alpha) * info['pool_backoff'],
                                  'deterministic': info['deterministic']}
        return self.cache[key]


class RepairedEndpointPortfolio(ExactYardPortfolio):
    """Separately named research interface; synthetic yards have no historical joint marks."""
    def sample(self, context, n=1, *, seed=None, rng=None):
        results = super().sample(context, n=n, seed=seed, rng=rng)
        for result in results:
            result['yard_value_origin'] = 'support_preserving_distribution_mixture'
            result['requires_joint_marks_resolution'] = True
            result['elapsed_live_seconds'] = None
            result['joint_marks_status'] = 'timing/out-of-bounds/recovery marks not identified for this endpoint'
        return results
