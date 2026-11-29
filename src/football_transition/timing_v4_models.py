"""Conditional distributions for observed uncensored game-clock labels only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

# Integer seconds 0..20 separately, then wide explicit tails through the quarter bound.
LOW = np.array(list(range(21)) + [21, 26, 31, 41, 61, 121])
HIGH = np.array(list(range(21)) + [25, 30, 40, 60, 120, 900])
WIDTH = HIGH - LOW + 1
GRID = np.arange(901)
RECONSTRUCTION = ((GRID[None, :] >= LOW[:, None]) & (GRID[None, :] <= HIGH[:, None])) / WIDTH[:, None]
FEATURES = ['action', 'mechanism_event', 'yardline_100', 'own_goal_distance', 'goal_proximity',
            'kickoff_touchback_spot']
TRY_ACTIONS = ['extra_point', 'two_point_run', 'two_point_pass']


def labels(seconds):
    values = np.asarray(seconds)
    if not (np.isfinite(values).all() and (values >= 0).all() and (values <= 900).all() and
            np.allclose(values, np.rint(values))):
        raise ValueError('Game-clock labels must be integer observations in0..900 seconds')
    return np.searchsorted(HIGH, values, side='left')


class TimingDistribution:
    def __init__(self, kind, seed=42):
        if kind not in ['action_empirical', 'mechanism_empirical', 'geometry_boost']:
            raise ValueError('Unknown timing model')
        self.kind, self.seed = kind, seed

    def fit(self, frame):
        target = labels(frame.game_clock_seconds)
        self.action = {}
        self.mechanism = {}
        for action, rows in frame.groupby('action').indices.items():
            counts = np.bincount(target[rows], minlength=len(LOW)) + .1
            self.action[action] = counts / counts.sum()
        for (a, e), rows in frame.groupby(['action','mechanism_event']).indices.items():
            counts = np.bincount(target[rows], minlength=len(LOW)) + 100 * self.action[a]
            self.mechanism[a, e] = counts / counts.sum()
        if self.kind == 'geometry_boost':
            self.categories = {c: sorted(frame[c].astype(str).unique()) for c in ['action','mechanism_event']}
            self.booster = LGBMClassifier(objective='multiclass', n_estimators=160, num_leaves=7,
                                          min_child_samples=100, reg_lambda=30, learning_rate=.04,
                                          random_state=self.seed, n_jobs=1, verbosity=-1,
                                          deterministic=True, force_col_wise=True)
            self.booster.fit(self.encode(frame), target)
        return self

    def encode(self, frame):
        x = frame[['action','mechanism_event','yardline_100','kickoff_touchback_spot']].copy()
        x['own_goal_distance'] = 100 - x.yardline_100
        x['goal_proximity'] = 1 / (1+x.yardline_100)
        for c, levels in self.categories.items():
            x[c] = pd.Categorical(x[c], categories=levels)
        return x[FEATURES]

    def predict(self, frame):
        output = np.stack([self.action[a] if self.kind == 'action_empirical' else
                           self.mechanism.get((a,e),self.action[a])
                           for a,e in zip(frame.action,frame.mechanism_event,strict=True)])
        if self.kind == 'geometry_boost':
            prediction = np.zeros_like(output)
            prediction[:,self.booster.classes_.astype(int)] = self.booster.predict_proba(self.encode(frame))
            output = .98*prediction + .02*output
        return output


def losses(probability, truth):
    target = labels(truth)
    # Exact log probability of the integer label under uniform-within-bin reconstruction.
    return -np.log(np.maximum(probability[np.arange(len(target)), target] / WIDTH[target], 1e-15))


def crps_losses(probability, truth):
    pmf = probability @ RECONSTRUCTION
    return np.square(pmf.cumsum(axis=1) - (GRID[None,:] >= np.asarray(truth)[:,None])).sum(axis=1)


def scores(probability, frame):
    y = frame.game_clock_seconds.to_numpy()
    pmf = probability @ RECONSTRUCTION
    cdf = pmf.cumsum(axis=1)
    result = {'rows': len(y), 'integer_nll': float(losses(probability,y).mean()),
              'crps_seconds': float(crps_losses(probability,y).mean()), 'tails': {}, 'intervals': {}}
    for threshold in [0,10,20,40]:
        predicted = pmf[:,0] if threshold==0 else pmf[:,GRID>=threshold].sum(axis=1)
        truth = (y==0) if threshold==0 else y>=threshold
        result['tails'][str(threshold)] = {'observed': int(truth.sum()), 'expected': float(predicted.sum()),
                                           'brier': float(np.square(predicted-truth).mean())}
    for mass in [.5,.8,.9]:
        lo = (cdf >= (1-mass)/2).argmax(axis=1)
        hi = (cdf >= 1-(1-mass)/2).argmax(axis=1)
        actual = (y>=lo)&(y<=hi)
        expected = cdf[np.arange(len(y)),hi] - np.where(lo>0,cdf[np.arange(len(y)),np.maximum(lo-1,0)],0)
        result['intervals'][str(mass)] = {'observed_coverage': float(actual.mean()),
                                          'forecast_implied_coverage': float(expected.mean()),
                                          'mean_width_seconds': float((hi-lo).mean())}
    rng = np.random.default_rng(42)
    yi = y.astype(int)
    pit = cdf[np.arange(len(y)),yi] - (1-rng.random(len(y)))*pmf[np.arange(len(y)),yi]
    result['randomized_pit_deciles'] = np.histogram(pit,bins=np.linspace(0,1,11))[0].tolist()
    result['by_action'] = {}
    result['by_action_event'] = {}
    nll,crps = losses(probability,y),crps_losses(probability,y)
    for key, rows in frame.reset_index(drop=True).groupby('action').indices.items():
        result['by_action'][key] = {'rows':len(rows),'integer_nll':float(nll[rows].mean()),'crps_seconds':float(crps[rows].mean())}
    for (a,e),rows in frame.reset_index(drop=True).groupby(['action','mechanism_event']).indices.items():
        result['by_action_event'][f'{a}|{e}'] = {'rows':len(rows),'integer_nll':float(nll[rows].mean()),'crps_seconds':float(crps[rows].mean())}
    return result


def support_key(action, event, rule):
    return action, event, float(rule) if action == 'kickoff' else None


class ConditionalTimingKernel:
    """Generate the physical event first, then a separately qualified clock draw."""
    def __init__(self, mechanism_kernel, model, reference, alpha, support, evidence):
        self.mechanism = mechanism_kernel
        self.model,self.reference,self.alpha,self.support = model,reference,alpha,set(support)
        self.quality = evidence.set_index(['game_id','play_id'])[['clean_mechanism','punt_crossed_los','utc_interval_seconds']]

    def sample(self, context,n=1,seed=None,rng=None):
        if seed is not None and rng is not None:
            raise ValueError('Use seed or rng, not both')
        rng = np.random.default_rng(seed) if rng is None else rng
        # Existing mechanism kernel enforces the pre-snap input allowlist.
        outcomes = self.mechanism.sample(context,n=n,rng=rng)
        for result in outcomes:
            action,event = context['action'],result['event']
            result.pop('live_seconds',None)
            source = result['source']
            key = None if source is None else (source['game_id'],source['play_id'])
            proxy = None if key is None or key not in self.quality.index else self.quality.loc[key,'utc_interval_seconds']
            result['timestamp_interval_proxy_seconds'] = None if proxy is None or pd.isna(proxy) else float(proxy)
            result['timestamp_interval_proxy_kind'] = 'unvalidated_source_timestamp_difference'
            result['live_seconds'] = None
            result['elapsed_live_seconds'] = None
            result['between_play_runoff'] = None
            value,reason = None,'unsupported_action_mechanism_or_kickoff_rule_cell'
            if action in TRY_ACTIONS:
                value,reason = 0.,'rule_zero_try'
            elif support_key(action,event,context.get('kickoff_touchback_spot',35)) in self.support and not result['requires_rule_resolution']:
                if key is None or key not in self.quality.index:
                    reason = 'sampled_mechanism_quality_unavailable'
                else:
                    quality = self.quality.loc[key]
                    if not quality.clean_mechanism:
                        reason = 'sampled_mechanism_outside_clean_cohort'
                    elif action=='punt' and not quality.punt_crossed_los:
                        reason = 'punt_crossing_evidence_unavailable'
                    else:
                        frame = pd.DataFrame([{'action':action,'mechanism_event':event,
                                               'yardline_100':context['yardline_100'],
                                               'kickoff_touchback_spot':context.get('kickoff_touchback_spot',35)}])
                        p = self.alpha*self.model.predict(frame)[0] + (1-self.alpha)*self.reference.predict(frame)[0]
                        b = int(rng.choice(len(LOW),p=p/p.sum()))
                        value = float(rng.integers(LOW[b],HIGH[b]+1))
                        reason = 'conditional_clean_uncensored_rule_stop_cohort'
            result['game_clock_seconds'] = value
            result['game_clock_seconds_kind'] = reason
            result['requires_timing_resolution'] = value is None
            result['timing_boundary'] = ('Live elapsed time is unidentified; timestamp proxy is not a substitute. '
                                        'Between-play runoff belongs to controller/rules; missing durations stay unknown.')
        return outcomes
