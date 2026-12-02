from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from football_transition.predictive.data import BINS, EVENTS
from football_transition.predictive.exact_yards import (
    GRID,
    DonorExact,
    WithinBin,
    clean_joint,
    forecast,
    losses,
    scores,
)
from football_transition.predictive.exact_yards_data import label
from football_transition.predictive.models import N_BINS, ZERO_BIN
from football_transition.predictive.sampling import Kernel


def stub_kernel(raw, positions, measured=None, live=None, include_cell=True):
    b = int(np.searchsorted(BINS[1:-1], 5, side='right'))
    d = pd.DataFrame({'ball_displacement': raw, 'yardline_100': positions,
                      'measured_game_clock_seconds': np.nan if measured is None else measured,
                      'live_seconds': np.nan if live is None else live})
    indices = np.arange(len(d))
    return SimpleNamespace(donors=d, groups={('run', 'advance', b): indices} if include_cell else {},
                           event_groups={('run', 'advance'): indices}, global_event_groups={'advance': indices}), b


def test_analytic_donor_weights_and_feasibility_before_timing_preferences():
    k, b = stub_kernel([5, 6, 5, 80], [50, 58, 50, 50])
    p, info = DonorExact(k).conditional('run', 50, 'advance', b)
    assert p[105] == pytest.approx(2 / (2 + np.exp(-1)))
    assert p[106] == pytest.approx(np.exp(-1) / (2 + np.exp(-1)))
    assert p.sum() == pytest.approx(1)
    assert info['interpolation_mass'] == 0
    k, b = stub_kernel([5] * 5 + [6] * 5 + [6], [50] * 11,
                       measured=[1.] * 5 + [np.nan] * 6, live=[np.nan] * 5 + [2.] * 5 + [np.nan])
    p, _ = DonorExact(k).conditional('run', 50, 'advance', b)
    # Both timing groups survive the first preference, then >=5 UTC-proxy donors win.
    assert p[106] == 1


def test_backoff_all_invalid_donors_becomes_exact_uniform_integer_fallback():
    k, b = stub_kernel([80, np.nan], [50, 50], include_cell=False)
    p, info = DonorExact(k).conditional('run', 50, 'advance', b)
    assert p[105] == .5 and p[106] == .5
    assert info['interpolation_mass'] == 1 and info['pool_backoff']
    k.groups = {}; k.event_groups = {}; k.global_event_groups = {}
    p, info = DonorExact(k).conditional('run', 6, 'advance', b)
    assert p[105] == 1 and info['interpolation_mass'] == 1


def test_fixed_rule_endpoints_and_exact_crps_infinite_nll_are_not_clipped():
    k, _ = stub_kernel([5], [50])
    for event, yard in [('incomplete', 0), ('offense_touchdown', 7),
                        ('defense_touchdown', -93), ('safety', -93)]:
        p, _ = DonorExact(k).conditional('dropback', 7, event, ZERO_BIN)
        assert p[yard + 100] == 1
    p = np.zeros((1, len(GRID))); p[0, 100] = 1
    frame = pd.DataFrame({'exact_yards': [5]})
    pred = {'pmf': p, 'observed_joint': np.array([0.]), 'interpolation': np.array([0.]),
            'pool_backoff': np.array([0.])}
    crps, nll = losses(pred, frame)
    assert crps[0] == 5 and np.isinf(nll[0])
    assert scores(pred, frame)['joint_nll_infinite']
    assert scores(pred, frame)['zero_observed_joint_mass'] == 1
    # Independent pairwise definition of CRPS for a nontrivial finite law.
    p[0, 100] = .3; p[0, 110] = .7
    exact = .3 * 5 + .7 * 5 - .3 * .7 * 10
    assert losses(pred, frame)[0][0] == pytest.approx(exact)


def test_completions_keep_joint_cells_and_do_not_read_realized_target_at_prediction():
    _k, b = stub_kernel([5, 6], [50, 50])
    train = pd.DataFrame({'action': ['run'] * 3, 'event': ['advance'] * 3, 'yard_bin': [b] * 3,
                          'yardline_100': [50] * 3, 'exact_yards': [5, 5, 6], 'eligible': [True] * 3,
                          'game_id': ['g'] * 3, 'play_id': [1, 2, 3], 'season': [2021] * 3})
    query = train.iloc[:1].copy()
    joint = np.zeros((1, len(EVENTS), N_BINS))
    joint[0, EVENTS.index('advance'), b] = .7
    joint[0, EVENTS.index('offense_touchdown'), ZERO_BIN] = .2
    joint[0, EVENTS.index('penalty'), ZERO_BIN] = .1
    clean, removed = clean_joint(joint, query)
    assert removed[0] == pytest.approx(.1)
    for kind in ['hierarchical', 'field_shrunk']:
        law = WithinBin(kind).fit(train)
        pred = forecast(law, clean, query)
        assert pred['pmf'][0, 150] == pytest.approx(2 / 9)
        assert pred['pmf'][0, [105, 106]].sum() == pytest.approx(7 / 9)
        p1 = law.conditional('run', 50, 'advance', b)[0].copy()
        query['exact_yards'] = 75
        np.testing.assert_array_equal(p1, law.conditional('run', 50, 'advance', b)[0])


def test_cohort_never_invents_missing_turnover_endpoint_and_scores_goal_endpoint():
    p = pd.DataFrame({'game_id': ['g'] * 4, 'play_id': [1, 2, 3, 4], 'action': ['dropback'] * 4,
                      'event': ['interception', 'offense_touchdown', 'incomplete', 'advance'],
                      'ball_displacement': [np.nan, 2, 0, 60], 'yardline_100': [50, 3, 50, 50],
                      'yard_bin': [ZERO_BIN, ZERO_BIN, ZERO_BIN, 16]})
    q = p[['game_id', 'play_id']].assign(clean_mechanism=True)
    rows = label(p, q)
    assert rows.target_status.iloc[0] == 'missing_displacement'
    assert rows.exact_yards.iloc[1] == 3 and rows.endpoint_transformed.iloc[1]
    assert rows.exact_yards.iloc[2] == 0
    assert rows.target_status.iloc[3] == 'inconsistent_geometry'


def test_reference_sampler_monte_carlo_matches_analytic_weighted_law():
    # Use the actual Kernel.sample implementation with all required historical marks.
    from football_transition.predictive.data import prepare_season

    from .test_transitions import raw_fixture
    raw, participation = raw_fixture()
    prepared, _ = prepare_season(raw, participation)
    donors = prepared.loc[prepared.action.eq('run')].copy()
    donors = pd.concat([donors.iloc[[0]]] * 3, ignore_index=True)
    donors['event'] = 'advance'; donors['ball_displacement'] = [5., 6., 5.]
    donors['yardline_100'] = [50., 58., 50.]
    donors['play_id'] = [1., 2., 3.]
    b = int(np.searchsorted(BINS[1:-1], 5, side='right')); donors['yard_bin'] = b
    class Model:
        def __init__(self):
            self.features = ['action', 'yardline_100']
        def predict_joint(self, frame):
            p = np.zeros((len(frame), len(EVENTS), N_BINS))
            p[:, EVENTS.index('advance'), b] = 1
            return p
    kernel = Kernel(Model(), donors, 'synthetic_test')
    p, _ = DonorExact(kernel).conditional('run', 50, 'advance', b)
    samples = kernel.sample({'action': 'run', 'yardline_100': 50}, n=2500, seed=42)
    observed = np.mean([s['ball_displacement'] == 5 for s in samples])
    assert abs(observed - p[105]) < .035  # >99.5% Hoeffding envelope at n2500.
