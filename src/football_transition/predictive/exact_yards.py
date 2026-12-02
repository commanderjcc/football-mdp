"""Finite exact-yard laws for the unchanged donor sampler and within-bin completions.

Restricted research contract: clean run/dropback mechanisms, integer field spots.
No timing, out-of-bounds or recovery marks are attached to synthetic endpoints.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .data import ALLOWED, BINS, EVENTS, FIXED_ZERO
from .models import N_BINS

GRID = np.arange(-100, 101)
CLEAN_EVENTS = ('advance', 'incomplete', 'sack', 'scramble', 'interception', 'fumble_lost',
                'offense_touchdown', 'defense_touchdown', 'safety')
KINDS = ('donor_exact', 'hierarchical', 'field_shrunk')
THRESHOLDS = (-10, 0, 5, 10, 20, 40)


def legal_yards(y, b):
    return (GRID >= BINS[b]) & (GRID < BINS[b + 1]) & (GRID > y - 100) & (GRID < y)


def deterministic(event, y):
    if event == 'offense_touchdown':
        return y
    if event in ('defense_touchdown', 'safety'):
        return y - 100
    if event == 'incomplete':
        return 0
    return None


class DonorExact:
    """Analytic pushforward of Kernel.sample; no donor Monte Carlo approximation."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.cache = {}

    def conditional(self, action, y, event, b):
        key = action, int(y), event, int(b)
        if key in self.cache:
            return self.cache[key]
        p = np.zeros(len(GRID), dtype=float)
        fixed = deterministic(event, y)
        if fixed is not None:
            p[int(fixed) + 100] = 1
            result = p, {'interpolation_mass': 0., 'pool_backoff': False, 'deterministic': True}
            self.cache[key] = result
            return result
        if event not in CLEAN_EVENTS or event in FIXED_ZERO:
            raise ValueError('Exact yard law only defined for clean scrimmage mechanisms')
        valid_grid = legal_yards(y, b)
        if not valid_grid.any():
            return p, {'interpolation_mass': 0., 'pool_backoff': False, 'deterministic': False}
        indices = self.kernel.groups.get((action, event, b))
        backoff = indices is None
        if indices is None:
            indices = self.kernel.event_groups.get((action, event))
        if indices is None:
            indices = self.kernel.global_event_groups.get(event)
        interpolation_mass = 1.
        if indices is not None:
            pool = self.kernel.donors.iloc[indices]
            raw = pool.ball_displacement
            feasible = (raw.notna() & raw.ge(BINS[b]) & raw.lt(BINS[b + 1]) & raw.gt(y - 100) & raw.lt(y))
            # The actual sampler keeps the original pool when no feasible donor exists.
            if feasible.any():
                pool = pool.loc[feasible]
            timed = pool.measured_game_clock_seconds.notna() | pool.live_seconds.notna()
            if timed.sum() >= 5:
                pool = pool.loc[timed]
            measured = pool.live_seconds.notna()
            if measured.sum() >= 5:
                pool = pool.loc[measured]
            weights = np.exp(-np.abs(pool.yardline_100.to_numpy() - y) / 8)
            weights /= weights.sum()
            raw = pool.ball_displacement.to_numpy()
            lo = max(float(BINS[b]), y - 100 + .001)
            hi = min(float(BINS[b + 1]) - .001, y - .001)
            copied = np.isfinite(raw) & (raw >= lo) & (raw <= hi)
            if not np.all(raw[copied] == np.rint(raw[copied])):
                raise ValueError('Noninteger donor support requires a generalized finite grid')
            np.add.at(p, raw[copied].astype(int) + 100, weights[copied])
            interpolation_mass = float(weights[~copied].sum())
        p[valid_grid] += interpolation_mass / valid_grid.sum()
        if not np.isclose(p.sum(), 1, atol=1e-12):
            raise ValueError('Analytic donor law lost probability mass')
        result = p, {'interpolation_mass': interpolation_mass, 'pool_backoff': backoff,
                     'deterministic': False}
        self.cache[key] = result
        return result


class WithinBin:
    """Training-only hierarchy, optionally shrunk local ten-yard field buckets."""

    def __init__(self, kind):
        if kind not in ('hierarchical', 'field_shrunk'):
            raise ValueError(kind)
        self.kind = kind
        self.cache = {}

    def fit(self, frame):
        self.counts = {}
        valid = frame.loc[frame.eligible & ~frame.event.isin(FIXED_ZERO)]
        for level in ('action', 'event', 'field'):
            cols = ['action', 'yard_bin']
            table = valid.copy()
            if level != 'action':
                cols += ['event']
            if level == 'field':
                table['field_bucket'] = (table.yardline_100 // 10).astype(int)
                cols += ['field_bucket']
            for key, group in table.groupby(cols, observed=True):
                self.counts[level, *key] = np.bincount(group.exact_yards.to_numpy(dtype=int) + 100,
                                                      minlength=len(GRID)).astype(float)
        self.training_keys = frame.loc[frame.eligible, ['game_id', 'play_id', 'season']].copy()
        return self

    def conditional(self, action, y, event, b):
        key = action, int(y), event, int(b)
        if key in self.cache:
            return self.cache[key]
        p = np.zeros(len(GRID), dtype=float)
        fixed = deterministic(event, y)
        if fixed is not None:
            p[int(fixed) + 100] = 1
        else:
            base_support = (GRID >= BINS[b]) & (GRID < BINS[b + 1]) & (GRID > -100) & (GRID < 100)
            # Half an observation per globally possible integer yard; then 20 parent pseudo-plays.
            parent = self.counts.get(('action', action, b), p) + .5 * base_support
            parent /= parent.sum()
            p = self.counts.get(('event', action, b, event), p) + 20 * parent
            p /= p.sum()
            if self.kind == 'field_shrunk':
                p = self.counts.get(('field', action, b, event, int(y // 10)), np.zeros(len(GRID))) + 50 * p
            p = p * legal_yards(y, b)
            if p.sum():
                p /= p.sum()
        result = p, {'interpolation_mass': 0., 'pool_backoff': False, 'deterministic': fixed is not None}
        self.cache[key] = result
        return result


def clean_joint(joint, frame):
    """Keep relative event/bin probabilities; condition explicitly on clean mechanism."""
    p = np.asarray(joint, dtype=float).copy()
    p[:, [i for i, e in enumerate(EVENTS) if e not in CLEAN_EVENTS], :] = 0
    removed = 1 - p.sum(axis=(1, 2))
    total = p.sum(axis=(1, 2), keepdims=True)
    if np.any(total <= 0):
        raise ValueError('No clean-mechanism probability')
    p /= total
    if not frame.action.isin(['run', 'dropback']).all():
        raise ValueError('Only run/dropback supported')
    return p, removed


def forecast(law, joint, frame):
    """Exact marginal PMF and observed joint event/yard mass, retaining every row."""
    n = len(frame)
    marginal = np.zeros((n, len(GRID)))
    observed_joint = np.zeros(n)
    interpolation = np.zeros(n)
    backoff = np.zeros(n)
    for (action, y), idx in frame.groupby(['action', 'yardline_100'], observed=True).indices.items():
        e_observed = frame.iloc[idx].event.to_numpy()
        yard_idx = frame.iloc[idx].exact_yards.to_numpy(dtype=int) + 100
        for event in CLEAN_EVENTS:
            if event not in ALLOWED[action]:
                continue
            ei = EVENTS.index(event)
            for b in range(N_BINS):
                weight = joint[idx, ei, b]
                if not np.any(weight):
                    continue
                conditional, info = law.conditional(action, int(y), event, b)
                if not np.isclose(conditional.sum(), 1, atol=1e-12):
                    raise ValueError(f'Positive joint mass has no yard support: {(action, y, event, b)}')
                marginal[idx] += weight[:, None] * conditional
                observed_joint[idx] += weight * conditional[yard_idx] * (e_observed == event)
                interpolation[idx] += weight * info['interpolation_mass']
                backoff[idx] += weight * info['pool_backoff']
    if not np.allclose(marginal.sum(axis=1), 1, atol=1e-10):
        raise ValueError('Marginal law lost mass')
    return {'pmf': marginal, 'observed_joint': observed_joint,
            'interpolation': interpolation, 'pool_backoff': backoff}


def losses(prediction, frame):
    p = prediction['pmf']
    truth = frame.exact_yards.to_numpy(dtype=int)
    cdf = np.cumsum(p, axis=1)[:, :-1]
    crps = ((cdf - (truth[:, None] <= GRID[None, :-1])) ** 2).sum(axis=1)
    with np.errstate(divide='ignore'):
        nll = -np.log(prediction['observed_joint'])
    return crps, nll


def scores(prediction, frame):
    crps, nll = losses(prediction, frame)
    p = prediction['pmf']
    truth = frame.exact_yards.to_numpy()
    calibration = {}
    for threshold in THRESHOLDS:
        prob = p[:, GRID >= threshold].sum(axis=1)
        observed = truth >= threshold
        calibration[str(threshold)] = {'observed': int(observed.sum()), 'forecast_count': float(prob.sum()),
                                       'brier': float(np.mean((prob - observed) ** 2))}
    return {'rows': len(frame), 'exact_yard_crps': float(crps.mean()),
            'joint_event_exact_yard_nll': float(nll.mean()) if np.isfinite(nll).all() else None,
            'joint_nll_infinite': bool(np.isinf(nll).any()), 'zero_observed_joint_mass': int(np.isinf(nll).sum()),
            'mean_interpolation_mass': float(prediction['interpolation'].mean()),
            'mean_pool_backoff_mass': float(prediction['pool_backoff'].mean()), 'thresholds': calibration}


def supported_events(train):
    counts = Counter(zip(train.loc[train.eligible, 'action'], train.loc[train.eligible, 'event'], strict=True))
    return {(a, e) for a in ('run', 'dropback') for e in CLEAN_EVENTS
            if e in ALLOWED[a] and (e in FIXED_ZERO or counts.get((a, e), 0) >= 20)}
