"""Stable, explicitly conditional endpoint-only research interface."""
from __future__ import annotations

import numpy as np

from .data import EVENTS
from .exact_yards import GRID, clean_joint, forecast
from .models import N_BINS


class ExactYardPortfolio:
    def __init__(self, laws, selected, support, provenance):
        self.laws = laws
        self.selected = selected
        self.supported_events = {tuple(key) for key in support}
        self.provenance = provenance
        self.kernel = laws['donor_exact'].kernel

    def _input(self, context):
        frame = self.kernel.frame(context)
        if not frame.action.isin(['run', 'dropback']).all():
            raise ValueError('Exact-yard research interface supports only clean run/dropback endpoints')
        y = float(frame.yardline_100.iloc[0])
        if y != round(y):
            raise ValueError('Only integer field spots have a validated exact-yard law')
        return frame

    def predict(self, context):
        frame = self._input(context)
        joint, removed = clean_joint(self.kernel.model.predict_joint(frame), frame)
        query = frame.assign(event='advance', exact_yards=0)
        result = forecast(self.laws[self.selected], joint, query)
        return {'yards': GRID.copy(), 'pmf': result['pmf'][0], 'joint_cells': joint[0],
                'removed_penalty_probability': float(removed[0]),
                'scope': 'conditional clean mechanism; observed supported endpoint cohort only',
                'provenance': self.provenance}

    def sample(self, context, n=1, *, seed=None, rng=None):
        if not isinstance(n, int) or n < 1:
            raise ValueError('n must be positive integer')
        if seed is not None and rng is not None:
            raise ValueError('Provide either rng or seed')
        rng = np.random.default_rng(seed) if rng is None else rng
        frame = self._input(context)
        support = self.kernel.support(context)
        joint, removed = clean_joint(self.kernel.model.predict_joint(frame), frame)
        x = frame.iloc[0]
        p = joint[0].ravel()
        result = []
        for cell in rng.choice(len(p), size=n, p=p):
            ei, b = divmod(int(cell), N_BINS)
            event = EVENTS[ei]
            supported = (x.action, event) in self.supported_events
            law, _ = self.laws[self.selected].conditional(x.action, int(x.yardline_100), event, b)
            yard = int(rng.choice(GRID, p=law)) if supported else None
            actor = 6 if event == 'offense_touchdown' else 0
            opponent = {'defense_touchdown': 6, 'safety': 2}.get(event, 0)
            turnover = event in ('interception', 'fumble_lost')
            result.append({'event': event, 'yard_bin': b, 'ball_displacement': yard,
                           'actor_points': actor, 'opponent_points': opponent,
                           'physical_possession': ('scoring_phase' if actor or opponent else
                                                   ('unresolved' if turnover else 'actor')),
                           'requires_rule_resolution': turnover or not supported,
                           'requires_endpoint_resolution': not supported,
                           'out_of_bounds': None, 'live_seconds': None, 'game_clock_seconds': None,
                           'between_play_runoff': None, 'source': None,
                           'yard_value_origin': 'analytic_marginal_draw' if self.selected == 'donor_exact'
                                                else 'trained_within_bin_distribution',
                           'yard_model_provenance': self.provenance,
                           'support': support,
                           'removed_penalty_probability': float(removed[0]),
                           'scope': 'conditional clean endpoint only; not complete action transition or donor marks'})
        return result
