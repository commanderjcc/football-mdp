"""Autoregressive outcome distributions: P(event|x) P(yard bin|event,x)."""
from __future__ import annotations

import hashlib
import importlib.metadata
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping

from .artifacts import load_model
from .data import ACTIONS, ALLOWED, BINS, CATEGORICAL, EVENTS, FIXED_ZERO
from .tracking import canonical, digest, write_json

N_BINS = len(BINS) - 1
ZERO_BIN = int(np.searchsorted(BINS[1:-1], 0, side='right'))


def constrain(joint: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    """Physical support only. No down/clock/line-to-gain constraints."""
    for a in ACTIONS:
        rows = np.flatnonzero(frame.action.to_numpy() == a)
        forbidden = [i for i, e in enumerate(EVENTS) if e not in ALLOWED[a]]
        joint[np.ix_(rows, forbidden, range(N_BINS))] = 0
    y = frame.yardline_100.to_numpy()
    feasible = ((BINS[1:][None, :] > (y - 100 + .001)[:, None]) &
                (BINS[:-1][None, :] < (y - .001)[:, None]))
    # Integer yard bins have integer support; exclude a bin if no integer gain fits.
    feasible &= ((np.ceil(BINS[:-1])[None, :] <= np.floor(y - .001)[:, None]) &
                 (np.ceil(y - 100 + .001)[:, None] <= (BINS[1:] - 1)[None, :]))
    for k, event in enumerate(EVENTS):
        if event in FIXED_ZERO:
            joint[:, k, :] = 0
            joint[:, k, ZERO_BIN] = 1  # overwritten below by retained event mass
        else:
            joint[:, k, :] *= feasible
    return joint


def normalize(joint: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    event_mass = joint.sum(axis=2)
    joint = constrain(joint, frame)
    # Normalize yard bins within event; retain original event probability.
    joint /= np.maximum(joint.sum(axis=2, keepdims=True), 1e-30)
    joint *= event_mass[:, :, None]
    for a in ACTIONS:
        rows = np.flatnonzero(frame.action.to_numpy() == a)
        forbidden = [i for i, e in enumerate(EVENTS) if e not in ALLOWED[a]]
        joint[np.ix_(rows, forbidden, range(N_BINS))] = 0
    joint /= np.maximum(joint.sum(axis=(1, 2), keepdims=True), 1e-30)
    return joint


@dataclass
class Empirical:
    features: list[str]
    width: int = 100
    shrinkage: float = 100

    def fit(self, train: pd.DataFrame) -> Empirical:
        self.global_counts = {}
        self.local_counts = {}

        def counts(group):
            events = np.bincount(group.event.map(EVENTS.index), minlength=len(EVENTS)).astype(float)
            yards = np.zeros((len(EVENTS), N_BINS))
            valid = group.ball_displacement.notna() | group.event.isin(FIXED_ZERO)
            for event, yard_bin in zip(group.loc[valid, 'event'], group.loc[valid, 'yard_bin'], strict=True):
                yards[EVENTS.index(event), int(yard_bin)] += 1
            return events, yards

        for action in ACTIONS:
            subset = train[train.action.eq(action)]
            events, yards = counts(subset)
            event_prior = np.array([.01 if e in ALLOWED[action] else 0 for e in EVENTS])
            events += event_prior
            global_event = events / events.sum()
            global_yards = (yards + .01) / (yards + .01).sum(axis=1, keepdims=True)
            self.global_counts[action] = global_event[:, None] * global_yards
            for bucket, group in subset.groupby((subset.yardline_100 // self.width).astype(int)):
                local_event, local_yards = counts(group)
                local_event += self.shrinkage * global_event
                local_event /= local_event.sum()
                local_yards += self.shrinkage * global_yards
                local_yards /= local_yards.sum(axis=1, keepdims=True)
                self.local_counts[action, int(bucket)] = local_event[:, None] * local_yards
        return self

    def predict_joint(self, frame: pd.DataFrame) -> np.ndarray:
        output = np.empty((len(frame), len(EVENTS), N_BINS), dtype=np.float32)
        groups = pd.DataFrame({'action': frame.action.to_numpy(),
                               'bucket': (frame.yardline_100.to_numpy() // self.width).astype(int)})
        for (action, bucket), idx in groups.groupby(['action', 'bucket']).groups.items():
            output[idx] = self.local_counts.get((action, bucket), self.global_counts[action])
        return normalize(output, frame)


class Heads:
    def __init__(self, features: list[str], kind: str, params: dict, seed: int = 42,
                 normalize_personnel: bool = False, refit_iterations: dict | None = None):
        self.features, self.kind, self.params, self.seed = features, kind, params, seed
        self.normalize_personnel = normalize_personnel
        self.refit_iterations = refit_iterations or {}

    def physical(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        if not getattr(self, 'normalize_personnel', False):
            return frame

        def personnel(value, offense):
            pairs = re.findall(r'(\d+)\s+([A-Z]+)', str(value).upper())
            if not pairs:
                return 'unknown'
            counts = {name: int(n) for n, name in pairs}
            if offense:
                return f"RB{counts.get('RB', 0) + counts.get('FB', 0)}_TE{counts.get('TE', 0)}_WR{counts.get('WR', 0)}"
            db = sum(counts.get(p, 0) for p in ['DB', 'CB', 'FS', 'SS', 'S'])
            front = sum(counts.get(p, 0) for p in ['DL', 'DE', 'DT', 'NT', 'LB', 'ILB', 'MLB', 'OLB'])
            return f'DB{db}_FRONT{front}'

        for c, offense in [('offense_personnel', True), ('defense_personnel', False)]:
            if c in frame:
                frame[c] = frame[c].map(lambda v, offense=offense: personnel(v, offense))
        if 'offense_formation' in frame:
            pistol = frame.offense_formation.eq('PISTOL')
            frame['offense_formation'] = np.select(
                [pistol, frame.shotgun.eq(1), frame.shotgun.eq(0)],
                ['PISTOL', 'SHOTGUN', 'UNDER CENTER'], default='unknown')
        return frame

    def encode(self, frame: pd.DataFrame, event: str | None = None) -> pd.DataFrame:
        x = self.physical(frame)[self.features].copy()
        if event is not None:
            x['sampled_event'] = event
        for c in x:
            if c in CATEGORICAL or c == 'sampled_event':
                x[c] = x[c].fillna('unknown').astype(str)
                if self.kind == 'lightgbm':
                    x[c] = pd.Categorical(x[c], categories=self.categories[c])
            else:
                x[c] = x[c].fillna(-999).astype(float)
        return x

    def learner(self, x: pd.DataFrame, head: str):
        params = self.params.copy()
        if head in self.refit_iterations:
            params['n_estimators' if self.kind == 'lightgbm' else 'iterations'] = self.refit_iterations[head]
        if self.kind == 'lightgbm':
            return LGBMClassifier(objective='multiclass', verbosity=-1, n_jobs=3,
                                   random_state=self.seed, deterministic=True, force_col_wise=True,
                                   **params)
        return CatBoostClassifier(loss_function='MultiClass', thread_count=3,
                                  random_seed=self.seed, verbose=False,
                                  allow_writing_files=getattr(self, 'checkpoint_dir', None) is not None,
                                  cat_features=[c for c in x if c in CATEGORICAL or c == 'sampled_event'],
                                  **params)

    def _fit_head(self, learner, x, y, kwargs: dict, name: str):
        directory = getattr(self, 'checkpoint_dir', None)
        if directory is not None:
            path = directory / f'{name}.joblib'
            metadata = directory / f'{name}.json'
            if path.exists() and metadata.exists():
                import json
                if digest(path) != json.loads(metadata.read_text())['sha256']:
                    raise ValueError(f'Corrupted completed-head checkpoint: {path}')
                print('Restored completed', name, 'head', flush=True)
                return load_model(path)
            if self.kind == 'catboost':
                learner.set_params(train_dir=str(directory / name))
                kwargs.update(save_snapshot=True, snapshot_file=str(directory / f'{name}.cbsnapshot'),
                              snapshot_interval=10)
        learner.fit(x, y, **kwargs)
        if directory is not None:
            temporary = path.with_suffix('.tmp')
            joblib.dump(learner, temporary, compress=3)
            temporary.replace(path)
            write_json(metadata, {'sha256': digest(path)})
            print('Saved completed', name, 'head checkpoint', flush=True)
        return learner

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame | None = None,
            checkpoint_root: Path | None = None) -> Heads:
        self.checkpoint_dir = None
        if checkpoint_root is not None:
            def frame_id(frame):
                if frame is None:
                    return None
                return {'columns': list(frame.columns), 'rows': len(frame),
                        'sha256': hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest()}
            identity = {'implementation': digest(Path(__file__)), 'features': self.features,
                        'params': self.params, 'seed': self.seed, 'kind': self.kind,
                        'normalize_personnel': getattr(self, 'normalize_personnel', False),
                        'refit_iterations': self.refit_iterations,
                        'train': frame_id(train), 'validation': frame_id(validation),
                        'packages': {p: importlib.metadata.version(p)
                                     for p in ['numpy', 'pandas', 'scikit-learn', 'lightgbm', 'catboost']}}
            self.checkpoint_key = hashlib.sha256(canonical(identity)).hexdigest()
            self.checkpoint_dir = checkpoint_root.resolve() / self.checkpoint_key
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            write_json(self.checkpoint_dir / 'identity.json', identity)

        physical = self.physical(train)
        self.categories = {c: sorted(physical[c].fillna('unknown').astype(str).unique())
                           for c in self.features if c in CATEGORICAL}
        self.categories['sampled_event'] = EVENTS
        self.prior = Empirical(self.features, width=10, shrinkage=100).fit(train)
        x = self.encode(train)
        self.event_model = self.learner(x, 'event')
        kwargs = {}
        if validation is not None:
            kwargs['eval_set'] = [(self.encode(validation), validation.event.map(EVENTS.index).to_numpy())]
            kwargs.update({'callbacks': [early_stopping(30, verbose=False)]} if self.kind == 'lightgbm'
                          else {'early_stopping_rounds': 30})
        self.event_model = self._fit_head(self.event_model, x, train.event.map(EVENTS.index).to_numpy(),
                                          kwargs, 'event')
        valid_yard = train.ball_displacement.notna() | train.event.isin(FIXED_ZERO)
        z = self.encode(train.loc[valid_yard])
        if self.kind == 'lightgbm':
            z['sampled_event'] = pd.Categorical(train.loc[valid_yard, 'event'], categories=EVENTS)
        else:
            z['sampled_event'] = train.loc[valid_yard, 'event'].astype(str)
        self.yard_model = self.learner(z, 'yard')
        kwargs = {}
        if validation is not None:
            valid_val = validation.ball_displacement.notna() | validation.event.isin(FIXED_ZERO)
            val_x = self.encode(validation.loc[valid_val])
            if self.kind == 'lightgbm':
                val_x['sampled_event'] = pd.Categorical(validation.loc[valid_val, 'event'], categories=EVENTS)
            else:
                val_x['sampled_event'] = validation.loc[valid_val, 'event'].astype(str)
            kwargs['eval_set'] = [(val_x, validation.loc[valid_val, 'yard_bin'].to_numpy())]
            kwargs.update({'callbacks': [early_stopping(30, verbose=False)]} if self.kind == 'lightgbm'
                          else {'early_stopping_rounds': 30})
        self.yard_model = self._fit_head(self.yard_model, z, train.loc[valid_yard, 'yard_bin'].to_numpy(),
                                         kwargs, 'yard')
        self.training_iterations = {}
        for name, learner in [('event', self.event_model), ('yard', self.yard_model)]:
            if self.kind == 'catboost':
                self.training_iterations[name] = int(learner.tree_count_)
            else:
                self.training_iterations[name] = int(learner.best_iteration_ or learner.n_estimators_)
        return self

    def predict_joint(self, frame: pd.DataFrame) -> np.ndarray:
        n = len(frame)
        event = np.zeros((n, len(EVENTS)), dtype=np.float32)
        event[:, self.event_model.classes_.astype(int)] = self.event_model.predict_proba(self.encode(frame))
        output = np.zeros((n, len(EVENTS), N_BINS), dtype=np.float32)
        for e, name in enumerate(EVENTS):
            valid = frame.action.isin([a for a in ACTIONS if name in ALLOWED[a]]).to_numpy()
            if not valid.any():
                continue
            if name in FIXED_ZERO:
                output[valid, e, ZERO_BIN] = event[valid, e]
            else:
                p = self.yard_model.predict_proba(self.encode(frame.loc[valid], name))
                rows = np.flatnonzero(valid)
                output[np.ix_(rows, [e], self.yard_model.classes_.astype(int))] = (
                    p * event[valid, e, None])[:, None, :]
        # Fixed prior mixing prevents numerically impossible rare events; tune on validation.
        output = normalize(output, frame)
        return .995 * output + .005 * self.prior.predict_joint(frame)


class Ensemble:
    def __init__(self, models: list, weights: list[float]):
        self.models, self.weights = models, weights
        self.features = sorted({f for model in models for f in model.features})

    def predict_joint(self, frame: pd.DataFrame) -> np.ndarray:
        output = None
        for model, weight in zip(self.models, self.weights, strict=True):
            prediction = model.predict_joint(frame) * weight
            output = prediction if output is None else output + prediction
        return output


def log_scores(joint: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    idx = np.arange(len(frame))
    event_idx = frame.event.map(EVENTS.index).to_numpy()
    event_p = joint.sum(axis=2)[idx, event_idx]
    cell_p = joint[idx, event_idx, frame.yard_bin.to_numpy().astype(int)]
    observed = (frame.ball_displacement.notna() | frame.event.isin(FIXED_ZERO)).to_numpy()
    return -np.log(np.maximum(np.where(observed, cell_p, event_p), 1e-12))


def score(joint: np.ndarray, frame: pd.DataFrame) -> dict:
    losses = log_scores(joint, frame)
    event_idx = frame.event.map(EVENTS.index).to_numpy()
    event_p = joint.sum(axis=2)
    onehot = np.eye(len(EVENTS))[event_idx]
    metrics = {'nll': float(losses.mean()), 'event_brier': float(np.square(event_p - onehot).sum(axis=1).mean()),
               'rows': len(frame), 'by_action': {}, 'event_calibration': {}}
    for action in sorted(frame.action.unique()):
        idx = frame.action.eq(action).to_numpy()
        metrics['by_action'][action] = {'rows': int(idx.sum()), 'nll': float(losses[idx].mean())}
    for e, name in enumerate(EVENTS):
        metrics['event_calibration'][name] = {'predicted': float(event_p[:, e].mean()),
                                             'observed': float((event_idx == e).mean()),
                                             'brier': float(np.square(event_p[:, e] - (event_idx == e)).mean())}
    metrics['zero_probability_truth_rows'] = int((losses >= -np.log(1e-12) - 1e-5).sum())
    return metrics


def binned_yard_crps(joint: np.ndarray, frame: pd.DataFrame) -> float:
    """Approximate physical-yard CRPS with bin midpoints, conditional on no penalty.

    This diagnoses the yard forecast; it is not the exact empirical-donor CRPS.
    Only nonpenalty scrimmage plays with known target displacement are scored.
    """
    mask = (frame.action.isin(['run', 'dropback', 'kneel', 'spike']) &
            ~frame.event.eq('penalty') & frame.ball_displacement.notna()).to_numpy()
    if not mask.any():
        return 0.0
    f = frame.loc[mask].reset_index(drop=True)
    p = joint[mask].copy()
    p[:, EVENTS.index('penalty'), :] = 0
    p /= np.maximum(p.sum(axis=(1, 2), keepdims=True), 1e-30)
    y = f.yardline_100.to_numpy()
    grid = np.arange(-100, 101)
    discrete = np.zeros((len(f), len(grid)), dtype=np.float32)
    centers = np.array([-25, -11, -5, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12, 17, 25, 37, 55])
    for e, event in enumerate(EVENTS):
        for b in range(N_BINS):
            if event == 'offense_touchdown':
                value = y
            elif event in ['defense_touchdown', 'safety']:
                value = y - 100
            elif event in FIXED_ZERO:
                value = np.zeros(len(f))
            else:
                value = np.clip(np.full(len(f), centers[b]), np.ceil(y - 99.999), np.floor(y - .001))
            indices = np.rint(value).astype(int).clip(-100, 100) + 100
            np.add.at(discrete, (np.arange(len(f)), indices), p[:, e, b])
    truth = f.ball_displacement.to_numpy().copy()
    truth[f.event.eq('offense_touchdown')] = y[f.event.eq('offense_touchdown')]
    defensive = f.event.isin(['defense_touchdown', 'safety'])
    truth[defensive] = y[defensive] - 100
    cdf = discrete.cumsum(axis=1)
    return float(np.square(cdf - (grid[None, :] >= truth[:, None])).sum(axis=1).mean())
