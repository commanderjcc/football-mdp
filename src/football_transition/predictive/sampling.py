"""MDP-facing joint physical-outcome sampler. Tactical inputs are rejected."""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .artifacts import load_model
from .data import ACTIONS, BINS, CATEGORICAL, EVENTS, FEATURES, FIXED_ZERO, MARKS
from .models import N_BINS


class Kernel:
    def __init__(self, model: Any, train: pd.DataFrame, dataset_id: str, raw_root: Path | None = None):
        self.model, self.dataset_id = model, dataset_id
        cols = list(dict.fromkeys(['game_id', 'play_id', 'season', 'event', 'yard_bin'] + FEATURES + MARKS))
        self.donors = train[cols].reset_index(drop=True).copy()
        if raw_root is not None:
            from pyarrow import parquet

            from .timing import COLUMNS, clock_marks
            frames = []
            for year in sorted(train.season.unique()):
                path = raw_root / f'play_by_play_{int(year)}.parquet'
                available = set(parquet.read_schema(path).names)
                missing_required = set(COLUMNS) - {'order_sequence'} - available
                if missing_required:
                    raise ValueError(f'Missing required timing columns: {sorted(missing_required)}')
                # The chronology policy also supports files with the entire optional sequence column absent.
                frames.append(clock_marks(pd.read_parquet(path, columns=[c for c in COLUMNS if c in available])))
            labels = pd.concat(frames, ignore_index=True)
            self.donors = self.donors.merge(labels, on=['game_id', 'play_id'], how='left',
                                           validate='one_to_one', sort=False)
        else:
            self.donors['measured_game_clock_seconds'] = np.nan
            self.donors['clock_label_source'] = 'unavailable'
        self.groups = self.donors.groupby(['action', 'event', 'yard_bin'], observed=True).indices
        self.event_groups = self.donors.groupby(['action', 'event'], observed=True).indices
        self.global_event_groups = self.donors.groupby('event', observed=True).indices
        self._forecast_cache = OrderedDict()
        self._positions = {a: np.sort(g.yardline_100.to_numpy()) for a, g in self.donors.groupby('action')}
        self._eras = {a: set(g.kickoff_touchback_spot.unique()) for a, g in self.donors.groupby('action')}

    def frame(self, context: dict) -> pd.DataFrame:
        unexpected = set(context) - set(FEATURES)
        if unexpected:
            raise ValueError(f'Inputs outside physical-state/action allowlist: {sorted(unexpected)}')
        if context.get('action') not in ACTIONS:
            raise ValueError(f'action must be one of {ACTIONS}')
        y = context.get('yardline_100')
        if not isinstance(y, (int, float)) or not np.isfinite(y) or not 0 < y < 100:
            raise ValueError('yardline_100 is distance from actor to opponent goal, strictly between 0 and 100')
        defaults = {c: 'unknown' if c in CATEGORICAL else -999.0 for c in FEATURES}
        defaults['kickoff_touchback_spot'] = 35.0
        defaults.update(context)
        for c in FEATURES:
            if c not in CATEGORICAL and (not isinstance(defaults[c], (int, float)) or not np.isfinite(defaults[c])):
                raise ValueError(f'{c} must be a finite number; omit it if unknown')
        if defaults['kickoff_touchback_spot'] not in [20, 25, 30, 35]:
            raise ValueError('kickoff_touchback_spot must be an NFL rule placement: 20, 25, 30 or 35')
        return pd.DataFrame([defaults])

    def _joint(self, frame: pd.DataFrame) -> np.ndarray:
        key = tuple(frame.iloc[0][self.model.features].tolist())
        if key not in self._forecast_cache:
            self._forecast_cache[key] = self.model.predict_joint(frame)[0]
            if len(self._forecast_cache) > 4096:
                self._forecast_cache.popitem(last=False)
        self._forecast_cache.move_to_end(key)
        return self._forecast_cache[key]

    def predict_events(self, context: dict) -> dict[str, float]:
        joint = self._joint(self.frame(context))
        return {e: float(joint[i].sum()) for i, e in enumerate(EVENTS) if joint[i].sum() > 0}

    def support(self, context: dict) -> dict:
        x = self.frame(context).iloc[0]
        positions = self._positions.get(x.action, np.array([]))
        nearby = int(np.searchsorted(positions, x.yardline_100 + 5, side='right') -
                     np.searchsorted(positions, x.yardline_100 - 5, side='left'))
        return {'action_training_plays': len(positions), 'nearby_training_plays': nearby,
                'sparse_field_support': nearby < 100,
                'unseen_kickoff_rule': bool(x.action == 'kickoff' and
                                           x.kickoff_touchback_spot not in self._eras.get(x.action, set()))}

    def timing_audit(self) -> dict:
        result = {}
        for action, group in self.donors.groupby('action'):
            observed = group.measured_game_clock_seconds.notna()
            proxy = ~observed & group.live_seconds.notna() & (action != 'kickoff')
            result[action] = {'donors': len(group), 'clock_observation_or_try_zero': int(observed.sum()),
                              'wall_proxy_fallback': int(proxy.sum()),
                              'missing': int((~observed & ~proxy).sum())}
        return result

    def sample(self, context: dict, n: int = 1, *, seed: int | None = None,
               rng: np.random.Generator | None = None) -> list[dict]:
        if not isinstance(n, int) or n < 1:
            raise ValueError('n must be a positive integer')
        if rng is not None and seed is not None:
            raise ValueError('Provide either a persistent rng or a seed')
        rng = np.random.default_rng(seed) if rng is None else rng
        frame = self.frame(context)
        x = frame.iloc[0]
        joint = self._joint(frame).astype(float)
        probabilities = joint.ravel() / joint.sum()
        cells = rng.choice(len(probabilities), size=n, p=probabilities)
        output = []
        support = self.support(context)
        pools = {}
        for cell in cells:
            e, b = divmod(int(cell), N_BINS)
            event = EVENTS[e]
            if cell not in pools:
                indices = self.groups.get((x.action, event, b))
                warning = None
                if indices is None:
                    indices = self.event_groups.get((x.action, event))
                    warning = 'yard_bin_interpolation'
                if indices is None:
                    indices = self.global_event_groups.get(event)
                    warning = 'action_event_extrapolation'
                if indices is not None:
                    pool = self.donors.iloc[indices]
                    if event not in FIXED_ZERO:
                        valid = (pool.ball_displacement.notna() &
                                 pool.ball_displacement.ge(BINS[b]) & pool.ball_displacement.lt(BINS[b + 1]) &
                                 pool.ball_displacement.gt(x.yardline_100 - 100) &
                                 pool.ball_displacement.lt(x.yardline_100))
                        if valid.any():
                            pool = pool.loc[valid]
                    if x.action == 'kickoff':
                        same_era = pool.kickoff_touchback_spot.eq(x.kickoff_touchback_spot)
                        if same_era.any():
                            pool = pool.loc[same_era]
                    timed = pool.measured_game_clock_seconds.notna() | (
                        pool.live_seconds.notna() & (x.action != 'kickoff'))
                    if timed.sum() >= 5:
                        pool = pool.loc[timed]
                    measured = pool.live_seconds.notna()
                    if measured.sum() >= 5:
                        pool = pool.loc[measured]
                    # Preserve joint marks from one actual play, preferring similar geometry.
                    weights = np.exp(-(pool.yardline_100.to_numpy() - x.yardline_100).__abs__() / 8)
                    cdf = np.cumsum(weights / weights.sum())
                    cdf[-1] = 1.0
                    pools[cell] = (pool.index.to_numpy(), cdf, warning)
                else:
                    warning = 'event_not_observed_in_training'
                    pools[cell] = (None, None, warning)
            indices, cdf, warning = pools[cell]
            donor = (None if indices is None else
                     self.donors.iloc[indices[int(np.searchsorted(cdf, rng.random()))]])
            y = float(x.yardline_100)
            displacement = None
            if event == 'offense_touchdown':
                displacement = y
            elif event in ['defense_touchdown', 'safety']:
                displacement = y - 100
            elif event == 'incomplete':
                displacement = 0.0
            elif event == 'touchback':
                placement = 20.0 if x.action == 'punt' else float(x.kickoff_touchback_spot)
                if donor is not None and pd.notna(donor.receiving_touchback_spot):
                    observed = float(donor.receiving_touchback_spot)
                    # Preserve landing-zone exceptions; translate ordinary placements across eras.
                    if x.action == 'punt' or observed != donor.kickoff_touchback_spot:
                        placement = observed
                displacement = y - placement
            elif event == 'field_goal_missed':
                if donor is not None and donor.return_yards > 0 and pd.notna(donor.ball_displacement):
                    displacement = float(np.clip(donor.ball_displacement, y - 99.99, y - .01))
                else:
                    displacement = y - max(20, y + 7)
            elif event not in FIXED_ZERO:
                lo = max(float(BINS[b]), y - 100 + .001)
                hi = min(float(BINS[b + 1]) - .001, y - .001)
                raw = float(donor.ball_displacement) if donor is not None else float('nan')
                if np.isfinite(raw) and lo <= raw <= hi:
                    displacement = raw
                else:
                    integer_lo, integer_hi = int(np.ceil(lo)), int(np.floor(hi))
                    if integer_lo <= integer_hi:
                        displacement = float(rng.integers(integer_lo, integer_hi + 1))
                    else:
                        displacement = float((lo + hi) / 2)
                    warning = warning or 'yard_bin_interpolation'
            actor_points = {'offense_touchdown': 6, 'field_goal_made': 3, 'extra_point_made': 1,
                            'try_success': 2}.get(event, 0)
            opponent_points = {'defense_touchdown': 6, 'safety': 2, 'defensive_try_score': 2}.get(event, 0)
            possession = 'actor'
            if event in ['interception', 'fumble_lost', 'punt', 'kickoff', 'touchback', 'field_goal_missed']:
                possession = 'opponent'
            if donor is not None and event in ['interception', 'fumble_lost'] and donor.double_turnover:
                possession = str(donor.observed_next_possession)
            requires_rules = (event in ['penalty', 'punt_blocked', 'field_goal_blocked']
                              or possession == 'unknown'
                              or (x.action == 'field_goal' and event == 'fumble_lost'))
            if requires_rules:
                possession = 'unresolved'
            if actor_points or opponent_points or x.action in ['extra_point', 'two_point_run', 'two_point_pass']:
                possession = 'scoring_phase'
            if x.action == 'field_goal' and y + 7 >= 100 and event == 'field_goal_missed':
                displacement = None
                possession = 'unresolved'
                requires_rules = True
                warning = 'unsupported_field_goal_geometry'
            live_seconds = (None if donor is None or pd.isna(donor.live_seconds)
                            else float(donor.live_seconds))
            clock_seconds = None
            clock_kind = 'unavailable'
            if x.action in ['extra_point', 'two_point_run', 'two_point_pass']:
                clock_seconds, clock_kind = 0.0, 'try_rule_zero'
            elif donor is not None and pd.notna(donor.measured_game_clock_seconds):
                clock_seconds = float(donor.measured_game_clock_seconds)
                clock_kind = str(donor.clock_label_source)
            elif x.action != 'kickoff' and live_seconds is not None:
                clock_seconds, clock_kind = live_seconds, 'wall_proxy'
            penalty = None
            if event == 'penalty':
                actor_points = opponent_points = None
                possession = 'unresolved'
                penalty = {'underlying_actor_points': None if donor is None else int(donor.actor_points),
                           'underlying_opponent_points': None if donor is None else int(donor.opponent_points),
                           'type': None if donor is None or pd.isna(donor.penalty_type) else str(donor.penalty_type),
                           'side': 'unknown' if donor is None else str(donor.penalty_side),
                           'observed_enforced_yards': None if donor is None or pd.isna(donor.penalty_yards)
                           else float(donor.penalty_yards),
                           'no_play': None if donor is None else bool(donor.no_play),
                           'underlying_event': None if donor is None else str(donor.base_event)}
            output.append({'event': event, 'ball_displacement': displacement,
                           'actor_points': actor_points, 'opponent_points': opponent_points,
                           'physical_possession': possession, 'live_seconds': live_seconds,
                           'game_clock_seconds': clock_seconds, 'game_clock_seconds_kind': clock_kind,
                           'out_of_bounds': None if donor is None or pd.isna(donor.out_of_bounds) else bool(donor.out_of_bounds),
                           'penalty': penalty, 'requires_rule_resolution': requires_rules,
                           'support': {**support, 'warning': warning},
                           'source': None if donor is None else {'dataset_id': self.dataset_id,
                               'game_id': str(donor.game_id), 'play_id': float(donor.play_id),
                               'season': int(donor.season)}})
        return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--context', required=True, help='JSON object of physical state and chosen action')
    parser.add_argument('--n', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    path = args.model
    if path is None:
        if Path('reports/chronology-v3/supersession.json').exists():
            parser.error('Default v1/v2 kernels are superseded by corrected chronology. '
                         'Specify --model from reports/chronology-v3/candidate.json for the corrected research kernel, '
                         'or an explicit historical model path for intentional reproduction.')
        manifest = Path('reports/deployment.json')
        if not manifest.exists():
            manifest = Path('reports/evaluated_model.json')
        path = Path(json.loads(manifest.read_text())['kernel_path'])
    # joblib is trusted-local only: never load untrusted downloaded model files.
    kernel = load_model(path)
    print(json.dumps(kernel.sample(json.loads(args.context), args.n, seed=args.seed), indent=2))


if __name__ == '__main__':
    main()
