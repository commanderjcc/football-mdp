"""V2-only, pre-snap feature ablations and shrunk action-specific mixtures."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .data import ACTIONS, EVENTS, FIXED_ZERO
from .models import Heads, log_scores

GEOMETRY = ['v2_own_goal_distance', 'v2_goal_proximity', 'v2_nearest_goal', 'v2_field_goal_distance']
PERSONNEL = ['v2_rb_fb', 'v2_te', 'v2_wr', 'v2_db', 'v2_front']
INTERACTIONS = ['v2_box_minus_skill_blockers', 'v2_box_per_available_blocker', 'v2_box_times_wr']
DEFINITIONS = {
    'v2_own_goal_distance': '100 - yardline_100',
    'v2_goal_proximity': '1 / (1 + yardline_100)',
    'v2_nearest_goal': 'min(yardline_100, 100-yardline_100)',
    'v2_field_goal_distance': 'yardline_100 + 17 for field_goal action; -999 otherwise',
    'v2_rb_fb': 'Count RB+FB from original pre-snap offense_personnel',
    'v2_te': 'Count TE from original pre-snap offense_personnel',
    'v2_wr': 'Count WR from original pre-snap offense_personnel',
    'v2_db': 'Count DB+CB+FS+SS+S from original pre-snap defense_personnel',
    'v2_front': 'Count DL+DE+DT+NT+LB+ILB+MLB+OLB from original pre-snap defense_personnel',
    'v2_box_minus_skill_blockers': 'defenders_in_box - (RB+FB+TE), personnel proxy, not actual blocking assignment',
    'v2_box_per_available_blocker': 'defenders_in_box / (5+RB+FB+TE), personnel proxy; five OL assumed only for proxy',
    'v2_box_times_wr': 'defenders_in_box * WR',
    'missing': '-999; unknown inputs are never treated as zero counts',
    'coverage': 'Same rows for every candidate. Separate common-coverage run/dropback slice requires valid '
                'offense and defense personnel and 1..11 box count; outcome never determines coverage.',
}


def counts(value):
    pairs = re.findall(r'(\d+)\s+([A-Z]+)', str(value).upper())
    if not pairs:
        return None
    return {name: int(n) for n, name in pairs}


def derived(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    y = frame.yardline_100
    result['v2_own_goal_distance'] = 100 - y
    result['v2_goal_proximity'] = 1 / (1 + y)
    result['v2_nearest_goal'] = np.minimum(y, 100 - y)
    result['v2_field_goal_distance'] = (y + 17).where(frame.action.eq('field_goal'), -999)
    off = frame.offense_personnel.map(counts)
    defense = frame.defense_personnel.map(counts)
    groups = {'v2_rb_fb': (off, ['RB', 'FB']), 'v2_te': (off, ['TE']), 'v2_wr': (off, ['WR']),
              'v2_db': (defense, ['DB', 'CB', 'FS', 'SS', 'S']),
              'v2_front': (defense, ['DL', 'DE', 'DT', 'NT', 'LB', 'ILB', 'MLB', 'OLB'])}
    for name, (source, positions) in groups.items():
        result[name] = source.map(lambda c, positions=positions:
                                  -999 if c is None else sum(c.get(p, 0) for p in positions))
    valid = result[['v2_rb_fb', 'v2_te', 'v2_wr']].ge(0).all(axis=1) & frame.defenders_in_box.between(1, 11)
    skill = result.v2_rb_fb + result.v2_te
    result['v2_box_minus_skill_blockers'] = (frame.defenders_in_box - skill).where(valid, -999)
    result['v2_box_per_available_blocker'] = (frame.defenders_in_box / (5 + skill)).where(valid, -999)
    result['v2_box_times_wr'] = (frame.defenders_in_box * result.v2_wr).where(valid, -999)
    return result.astype(float)


def covered(frame: pd.DataFrame) -> np.ndarray:
    x = derived(frame)
    return (frame.action.isin(['run', 'dropback']) & x[PERSONNEL].ge(0).all(axis=1) &
            frame.defenders_in_box.between(1, 11)).to_numpy()


class ResearchHeads(Heads):
    """Keep v1 module and serialized kernels unchanged; train on one CPU thread."""
    def physical(self, frame: pd.DataFrame) -> pd.DataFrame:
        new = [c for c in self.features if c.startswith('v2_')]
        output = super().physical(frame)
        if new:
            output[new] = derived(frame)[new]
        return output

    def learner(self, x: pd.DataFrame, head: str):
        model = super().learner(x, head)
        return model.set_params(**({'n_jobs': 1} if self.kind == 'lightgbm' else {'thread_count': 1}))


def likelihoods(predictions: list[np.ndarray], frame: pd.DataFrame) -> np.ndarray:
    return np.stack([np.exp(-log_scores(p, frame)) for p in predictions], axis=1).astype(float)


def fit_weights(likelihood: np.ndarray, prior: np.ndarray, strength: float) -> np.ndarray:
    """Simplex likelihood with a fixed L2 pseudo-play penalty; no assessment access."""
    if not len(likelihood):
        return prior.copy()

    def objective(weights):
        probabilities = np.maximum(likelihood @ weights, 1e-12)
        loss = -np.log(probabilities).sum() + strength * .5 * np.square(weights - prior).sum()
        gradient = -(likelihood / probabilities[:, None]).sum(axis=0) + strength * (weights - prior)
        return loss / len(likelihood), gradient / len(likelihood)

    answer = minimize(objective, prior, jac=True, method='SLSQP', bounds=[(0., 1.)] * len(prior),
                      constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1,
                                   'jac': lambda w: np.ones(len(w))},
                      options={'maxiter': 200, 'ftol': 1e-8})
    if not answer.success or not np.isfinite(answer.x).all():
        raise RuntimeError(f'Mixture calibration failed: {answer.message}')
    weights = np.maximum(answer.x, 0)
    return weights / weights.sum()


class ActionWeights:
    def fit(self, predictions: list[np.ndarray], calibration: pd.DataFrame, *, strength=500., minimum=100):
        p = likelihoods(predictions, calibration)
        self.global_weights = fit_weights(p, np.array([.5, .5, 0.]), 200.)
        self.by_action = {}
        self.support = {}
        for action in ACTIONS:
            rows = calibration.action.eq(action).to_numpy()
            n = int(rows.sum())
            self.support[action] = n
            self.by_action[action] = (fit_weights(p[rows], self.global_weights, strength)
                                      if n >= minimum else self.global_weights.copy())
        self.strength, self.minimum = strength, minimum
        return self

    def mix(self, predictions: list[np.ndarray], frame: pd.DataFrame, *, global_only=False):
        result = np.zeros_like(predictions[0])
        for action in ACTIONS:
            rows = frame.action.eq(action).to_numpy()
            w = self.global_weights if global_only else self.by_action[action]
            for forecast, weight in zip(predictions, w, strict=True):
                result[rows] += weight * forecast[rows]
        return result

    def metadata(self):
        return {'component_order': ['physical_lightgbm', 'context_catboost', 'field_empirical'],
                'global': self.global_weights.tolist(),
                'by_action': {k: v.tolist() for k, v in self.by_action.items()},
                'calibration_support': self.support, 'strength': self.strength, 'minimum': self.minimum}


def diagnostics(joint: np.ndarray, frame: pd.DataFrame) -> dict:
    """Binary proper scores/calibration for rare events and nonpenalty scrimmage tails."""
    result = {}
    groups = {'turnover_event': ['interception', 'fumble_lost', 'defense_touchdown'],
              'offense_touchdown': ['offense_touchdown'], 'safety': ['safety'],
              'blocked_kick': ['punt_blocked', 'field_goal_blocked'], 'sack': ['sack']}

    def binary(name, probability, truth):
        truth = np.asarray(truth, dtype=float)
        probability = np.asarray(probability, dtype=float)
        if not len(truth):
            return
        result[name] = {'rows': len(truth), 'observed_count': int(truth.sum()),
                        'expected_count': float(probability.sum()),
                        'brier': float(np.square(probability - truth).mean()),
                        'binary_nll': float(-(truth * np.log(np.maximum(probability, 1e-12)) +
                                              (1 - truth) * np.log(np.maximum(1 - probability, 1e-12))).mean()),
                        'reliability': []}
        # Fixed probability ranges, not fitted bins or assessment calibration parameters.
        for lo, hi in zip([0, .005, .02, .1, .5], [.005, .02, .1, .5, 1.000001], strict=True):
            subset = (probability >= lo) & (probability < hi)
            if subset.any():
                result[name]['reliability'].append({'lo': lo, 'hi': min(hi, 1.), 'rows': int(subset.sum()),
                                                   'predicted': float(probability[subset].mean()),
                                                   'observed': float(truth[subset].mean())})

    for name, events in groups.items():
        probability = joint[:, [EVENTS.index(e) for e in events], :].sum(axis=(1, 2))
        binary(name, probability, frame.event.isin(events))
    from .data import BINS
    rows = (frame.action.isin(['run', 'dropback']) & ~frame.event.eq('penalty') &
            frame.ball_displacement.notna()).to_numpy()
    probability = joint[rows].copy()
    probability[:, EVENTS.index('penalty'), :] = 0
    probability /= probability.sum(axis=(1, 2), keepdims=True)
    target = frame.loc[rows, 'ball_displacement'].to_numpy().copy()
    selected = frame.loc[rows]
    target[selected.event.eq('offense_touchdown')] = selected.loc[selected.event.eq('offense_touchdown'), 'yardline_100']
    defensive = selected.event.isin(['defense_touchdown', 'safety'])
    target[defensive] = selected.loc[defensive, 'yardline_100'].to_numpy() - 100
    for threshold, name in [(20, 'gain_at_least_20'), (-1, 'gain_negative')]:
        include = BINS[:-1] >= threshold if threshold == 20 else BINS[1:] <= 0
        p = np.zeros(rows.sum())
        for e, event in enumerate(EVENTS):
            if event == 'offense_touchdown':
                valid = selected.yardline_100.to_numpy() >= 20 if threshold == 20 else np.zeros(rows.sum(), bool)
                p += probability[:, e, :].sum(axis=1) * valid
            elif event in ['defense_touchdown', 'safety']:
                p += probability[:, e, :].sum(axis=1) * (threshold == -1)
            elif event not in FIXED_ZERO:
                p += probability[:, e, include].sum(axis=1)
        binary(name, p, target >= 20 if threshold == 20 else target < 0)
    return result
