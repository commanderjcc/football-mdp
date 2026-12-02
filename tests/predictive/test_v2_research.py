import numpy as np
import pandas as pd
import pytest

from football_transition.predictive.data import EVENTS
from football_transition.predictive.models import N_BINS
from football_transition.predictive.v2_models import ActionWeights, covered, derived, diagnostics, fit_weights
from football_transition.predictive.v2_research import FOLDS


def test_chronology_is_pre2025_with_disjoint_roles():
    for fold in FOLDS:
        assert max(fold['train']) < min(fold['calibration']) < min(fold['assessment']) < 2025


def test_features_use_only_declared_presnap_information():
    frame = pd.DataFrame({'action': ['run', 'dropback', 'field_goal'], 'yardline_100': [2., 75., 40.],
                          'offense_personnel': ['1 RB, 1 TE, 3 WR', 'unknown', '1 RB, 1 TE, 3 WR'],
                          'defense_personnel': ['4 DL, 2 LB, 5 DB', 'unknown', '4 DL, 2 LB, 5 DB'],
                          'defenders_in_box': [7., -999., 6.]})
    expected = derived(frame)
    assert expected.v2_nearest_goal.tolist() == [2, 25, 40]
    assert expected.v2_field_goal_distance.tolist() == [-999, -999, 57]
    assert expected.v2_box_minus_skill_blockers.iloc[0] == 5
    assert expected.v2_box_per_available_blocker.iloc[0] == 1
    assert expected.v2_wr.iloc[1] == -999
    assert expected.v2_box_times_wr.iloc[1] == -999
    assert covered(frame).tolist() == [True, False, False]
    frame['down'], frame['score'], frame['air_yards'] = 4, 17, 50
    pd.testing.assert_frame_equal(expected, derived(frame))


def test_weight_fitting_is_simplex_and_shrinks_with_sparse_data():
    likelihood = np.tile([.8, .1, .1], (20, 1))
    prior = np.array([.5, .5, 0.])
    raw = fit_weights(likelihood, prior, 0)
    shrunk = fit_weights(likelihood, prior, 500)
    assert raw[0] > .99
    assert prior[0] < shrunk[0] < raw[0]
    assert shrunk.sum() == pytest.approx(1)
    np.testing.assert_array_equal(fit_weights(np.empty((0, 3)), prior, 500), prior)


def test_action_calibration_falls_back_and_preserves_normalization():
    n = 120
    frame = pd.DataFrame({'action': ['run'] * 110 + ['spike'] * 10,
                          'event': ['advance'] * n, 'yard_bin': 5, 'ball_displacement': 0.})
    forecasts = []
    for p in [.7, .4, .2]:
        joint = np.zeros((n, len(EVENTS), N_BINS))
        joint[:, EVENTS.index('advance'), 5] = p
        joint[:, EVENTS.index('penalty'), 5] = 1 - p
        forecasts.append(joint)
    fitted = ActionWeights().fit(forecasts, frame)
    np.testing.assert_array_equal(fitted.by_action['spike'], fitted.global_weights)
    np.testing.assert_allclose(fitted.mix(forecasts, frame).sum(axis=(1, 2)), 1)
    assert fitted.metadata()['calibration_support']['spike'] == 10


def test_tail_calibration_handles_scoring_geometry():
    frame = pd.DataFrame({'action': ['run', 'dropback'], 'yardline_100': [30., 50.],
                          'event': ['offense_touchdown', 'defense_touchdown'],
                          'ball_displacement': [0., 0.]})
    joint = np.zeros((2, len(EVENTS), N_BINS))
    joint[0, EVENTS.index('offense_touchdown'), 5] = 1
    joint[1, EVENTS.index('defense_touchdown'), 5] = 1
    report = diagnostics(joint, frame)
    assert report['gain_at_least_20']['observed_count'] == 1
    assert report['gain_at_least_20']['brier'] == 0
    assert report['gain_negative']['observed_count'] == 1
    assert report['gain_negative']['brier'] == 0


def test_preservation_guard_rejects_mutated_v1_artifact(tmp_path):
    from football_transition.predictive.tracking import digest
    from football_transition.predictive.v2_models import DEFINITIONS
    from football_transition.predictive.v2_research import CANDIDATES, dependencies, validate_protocol
    artifact = tmp_path / 'v1.txt'
    artifact.write_text('frozen-v1')
    protocol = {'folds': FOLDS, 'candidates': CANDIDATES, 'feature_definitions': DEFINITIONS,
                'dataset_id': 'test', 'dependencies': dependencies(),
                'v1_preserved': {'v1.txt': digest(artifact)}}
    validate_protocol(tmp_path, protocol, {'dataset_id': 'test'})
    artifact.write_text('changed')
    with pytest.raises(ValueError, match='V1 preservation'):
        validate_protocol(tmp_path, protocol, {'dataset_id': 'test'})


def test_frozen_mixture_uses_action_only_and_rejects_invalid_weights():
    from football_transition.predictive.data import ACTIONS
    from football_transition.predictive.v2_candidate import FrozenMixture

    class ConstantModel:
        def __init__(self, e):
            self.e = e

        def predict_joint(self, frame):
            p = np.zeros((len(frame), len(EVENTS), N_BINS))
            p[:, EVENTS.index(self.e), 5] = 1
            return p

    models = [ConstantModel('advance'), ConstantModel('incomplete')]
    weights = {a: [.25, .75] for a in ACTIONS}
    weights['run'] = [1, 0]
    model = FrozenMixture(models, weights)
    frame = pd.DataFrame({'action': ['run', 'dropback'], 'event': ['penalty', 'penalty']})
    p = model.predict_joint(frame)
    assert p[0, EVENTS.index('advance')].sum() == 1
    assert p[1, EVENTS.index('advance')].sum() == .25
    frame['event'] = 'safety'
    np.testing.assert_array_equal(p, model.predict_joint(frame))
    weights['run'] = [-1, 2]
    with pytest.raises(ValueError, match='weights'):
        FrozenMixture(models, weights)
