"""Boundary and paired-bootstrap checks for the analysis estimands."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    'half_calibration', Path(__file__).parents[2] / 'scripts/kernel/end_of_half_calibration.py')
calibration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)


def test_stratum_boundaries_and_score_split():
    df = pd.DataFrame({'quarter': [2, 2, 2, 4, 4, 4, 1, 5],
                       'quarter_seconds_remaining': [120, 121, 300, 120, 0, 301, 60, 100],
                       'score_differential': [0, 0, 0, -1, 0, 0, -1, -1]})
    masks = calibration.strata(df)
    np.testing.assert_array_equal(sum(masks[k].astype(int) for k in calibration.STRATA[:4]), 1)
    assert masks['Q2 final 2:00'].tolist() == [True, False, False, False, False, False, False, False]
    assert masks['Q2/Q4 2:00–5:00'].sum() == 2
    assert masks['Q4 final 2:00 trailing'].sum() == 1
    assert masks['Q4 final 2:00 leading/tied'].sum() == 1


def test_shared_game_bootstrap_preserves_constant_stratum_contrast():
    rows = []
    for game in ('a', 'b', 'c'):
        for quarter, seconds, score in ((2, 60, 0), (4, 60, -1), (4, 60, 0), (2, 180, 0), (1, 500, 0)):
            rows.append((game, quarter, seconds, score, 0.))
    df = pd.DataFrame(rows, columns=['game_id', 'quarter', 'quarter_seconds_remaining',
                                    'score_differential', 'p_prevent'])
    pred = {'event': np.full(len(df), .25), 'Live median (s)': np.full(len(df), 5.)}
    obs = {'event': np.where(df.quarter == 1, 0., 1.), 'Live median (s)': np.full(len(df), 5.)}
    from types import SimpleNamespace
    groups = np.ones((len(df), 1, 1))
    params = SimpleNamespace(time_mu=np.array([[np.log(5)]]), time_sigma=np.array([[.2]]))
    result = calibration.summarize(df, pred, obs, groups, params, 100, 1)
    np.testing.assert_allclose(result['Q2 final 2:00']['metrics']['Live median (s)']['ci95'], 0, atol=1e-10)
    metric = result['Q2 final 2:00']['metrics']['event']
    np.testing.assert_allclose(metric['ci95'], [.75, .75])
    np.testing.assert_allclose(metric['difference_vs_else']['ci95'], [1., 1.])


def test_live_mixture_uses_mechanism_distribution_before_observing_outcome():
    from types import SimpleNamespace

    from football_transition.core.dataset import DEFENSE_WEIGHTS, OFFENSE_WEIGHTS
    from football_transition.kernel.data import N_BANDS, N_BINS

    n = 3
    df = pd.DataFrame({'band': [0]*n, 'y': [10]*n, 'gain_i': [0]*n,
                       'mechanism': ['incomplete']*n, 'event': ['incomplete']*n,
                       'out_of_bounds': [False]*n, 'live_seconds': [3., 5., 7.],
                       'live_label_status': ['ok']*n})
    for columns in (OFFENSE_WEIGHTS, DEFENSE_WEIGHTS):
        for j, column in enumerate(columns):
            df[column] = float(j == 0)
    mech = np.zeros((4, 4, N_BANDS, 5))
    mech[..., 1] = 1
    gain = np.zeros((4, 4, N_BANDS, 199))
    gain[..., 99] = 1
    params = SimpleNamespace(oob=np.zeros((4, N_BINS)),
                             time_mu=np.full((4, N_BINS+3), np.log(5)),
                             time_sigma=np.full((4, N_BINS+3), .2))
    kernel = SimpleNamespace(params=params, _mech=mech, _play_pmf=gain)
    pred, obs, groups = calibration.predictions(kernel, df)
    np.testing.assert_allclose(pred['Live median (s)'], 5)
    np.testing.assert_allclose(groups[:, 0, N_BINS], 1)
    np.testing.assert_array_equal(obs['Live 90% coverage'], [0, 1, 0])
    assert np.isnan(pred['OOB | observed play/gain']).all()


def test_cached_likelihood_matches_existing_evaluator():
    from football_transition.core.dataset import DEFENSE_WEIGHTS, OFFENSE_WEIGHTS
    from football_transition.kernel.data import MECHANISMS, N_BANDS, N_BINS, SACK_BINS
    from football_transition.kernel.evaluate import snap_probabilities

    rng = np.random.default_rng(7)
    df = pd.DataFrame({'y': [65, 65, 5, 95, 50, 50], 'band': [4, 4, 0, 6, 4, 4],
                       'mechanism': pd.Categorical(['play', 'play', 'play', 'sack', 'interception',
                                                   'incomplete'], categories=MECHANISMS),
                       'event': ['normal', 'normal', 'offense_td', 'safety', 'interception', 'incomplete'],
                       'gain_i': [11, 13, 5, -5, 4, 0]})
    for cols in (OFFENSE_WEIGHTS, DEFENSE_WEIGHTS):
        weights = rng.dirichlet(np.ones(4), size=len(df))
        for j, col in enumerate(cols):
            df[col] = weights[:, j]
    draws = {k: rng.dirichlet(np.ones(n), size=(3, 4, 4, N_BANDS))
             for k, n in [('mech', 5), ('gain', N_BINS), ('sack', SACK_BINS)]}
    np.testing.assert_allclose(calibration.score_probabilities(draws, df), snap_probabilities(draws, df),
                               rtol=1e-13, atol=1e-15)
