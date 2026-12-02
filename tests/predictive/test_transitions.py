import json
import subprocess
import sys
import types
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from football_transition.predictive.data import EVENTS, FEATURES, FIXED_ZERO, prepare_season
from football_transition.predictive.models import N_BINS, Empirical, Heads, normalize
from football_transition.predictive.sampling import Kernel


def prepared():
    # Synthetic fixture schema independent of network or large ignored datasets.
    rows = []
    for game, action, event, y, gain in [
        ('g1', 'run', 'advance', 50, 3), ('g2', 'dropback', 'incomplete', 50, 0),
        ('g3', 'dropback', 'offense_touchdown', 5, 5), ('g4', 'dropback', 'interception', 50, -10),
        ('g5', 'punt', 'touchback', 45, 25), ('g6', 'kickoff', 'touchback', 65, 30),
    ] * 10:
        d = dict.fromkeys(FEATURES, 'unknown')
        d.update(game_id=game, play_id=len(rows), season=2024, action=action, event=event,
                 yardline_100=float(y), shotgun=0., defenders_in_box=6., temp=65., wind=5.,
                 kickoff_touchback_spot=35., yard_bin=5 if event in FIXED_ZERO else 8,
                 model_yards=0 if event in FIXED_ZERO else gain, yards_gained=gain,
                 return_yards=0., kick_distance=45., penalty_yards=np.nan, penalty_type=None,
                 penalty_side='unknown', no_play=0, out_of_bounds=0, live_seconds=5.,
                 ball_displacement=float(gain), displacement_observed=True, touchback=int(event == 'touchback'),
                 fumble_lost=0, interception=int(event == 'interception'), complete_pass=0,
                 base_event=event, actor_points=0, opponent_points=0, observed_next_actor_coordinate=20.,
                 observed_next_possession='opponent', receiving_touchback_spot=35. if action == 'kickoff' else 20.,
                 double_turnover=False, raw_touchdown=0.)
        rows.append(d)
    # Correct bins for actual observed gains.
    from football_transition.predictive.data import BINS
    frame = pd.DataFrame(rows)
    frame['yard_bin'] = np.searchsorted(BINS[1:-1], frame.model_yards, side='right')
    return frame


def test_distribution_and_sampling_physical_boundaries():
    train = prepared()
    model = Empirical(['action', 'yardline_100']).fit(train)
    kernel = Kernel(model, train, 'synthetic')
    for action in ['run', 'dropback', 'punt', 'kickoff']:
        context = {'action': action, 'yardline_100': 1}
        joint = model.predict_joint(kernel.frame(context))
        assert joint.shape == (1, len(EVENTS), N_BINS)
        assert np.isclose(joint.sum(), 1)
        assert (joint >= 0).all()
        samples = kernel.sample(context, n=100, seed=42)
        assert samples == kernel.sample(context, n=100, seed=42)
        for sample in samples:
            delta = sample['ball_displacement']
            assert delta is None or -99 <= delta <= 1
            if sample['event'] == 'offense_touchdown':
                assert sample['actor_points'] == 6 and delta == 1
            if sample['event'] == 'incomplete':
                assert delta == 0
    with pytest.raises(ValueError, match='allowlist'):
        kernel.sample({'action': 'run', 'yardline_100': 50, 'down': 4})
    with pytest.raises(ValueError, match='yardline'):
        kernel.sample({'action': 'run', 'yardline_100': 0})


def test_corrected_candidate_quickstart_reads_legacy_kernel(tmp_path, monkeypatch):
    from football_transition.predictive.tracking import digest

    train = prepared()
    kernel = Kernel(Empirical(['action', 'yardline_100']).fit(train), train, 'synthetic')
    run = tmp_path / 'experiments/corrected'
    run.mkdir(parents=True)
    path = run / 'kernel.joblib'
    old_module = types.ModuleType('football_transition.sampling')
    old_module.Kernel = Kernel
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, old_module.__name__, old_module)
        patch.setattr(Kernel, '__module__', old_module.__name__)
        joblib.dump(kernel, path, compress=3)
    (run / 'source.zip').write_bytes(b'synthetic source archive')
    (run / 'run.json').write_text(json.dumps({
        'dataset': {'files': []}, 'code': {'snapshot_sha256': digest(run / 'source.zip')},
        'artifacts': {'kernel.joblib': {'sha256': digest(path)}},
    }))
    reports = tmp_path / 'reports/chronology-v3'
    reports.mkdir(parents=True)
    (reports / 'supersession.json').write_text('{}')
    candidate = reports / 'candidate.json'
    candidate.write_text(json.dumps({'run_id': run.name, 'kernel_path': str(path.relative_to(tmp_path))}))
    metadata = json.loads(candidate.read_text())
    bin_dir = Path(sys.executable).parent
    subprocess.run([bin_dir / 'football-predictive-exp', 'verify', metadata['run_id']],
                   cwd=tmp_path, check=True, capture_output=True)
    context = {'action': 'dropback', 'yardline_100': 65, 'shotgun': 1}
    for command in ('football-sample', 'football-predictive-sample'):
        output = subprocess.check_output(
            [bin_dir / command, '--model', metadata['kernel_path'], '--context', json.dumps(context), '--n', '3'],
            cwd=tmp_path,
        )
        assert json.loads(output) == kernel.sample(context, n=3, seed=42)


def test_missing_displacement_does_not_become_zero_in_empirical():
    train = prepared()
    extra = train[train.event.eq('interception')].copy()
    extra['ball_displacement'] = np.nan
    extra['yard_bin'] = 5
    a = Empirical(FEATURES).fit(train)
    b = Empirical(FEATURES).fit(pd.concat([train, extra], ignore_index=True))
    index = EVENTS.index('interception')
    first = a.global_counts['dropback'][index]
    second = b.global_counts['dropback'][index]
    np.testing.assert_allclose(first / first.sum(), second / second.sum())


def test_autoregressive_heads_are_normalized_and_forbidden_pairs_zero():
    train = prepared()
    model = Heads(['action', 'yardline_100'], 'lightgbm',
                  {'n_estimators': 3, 'num_leaves': 4, 'min_child_samples': 2}).fit(train)
    p = model.predict_joint(train.iloc[:6])
    np.testing.assert_allclose(p.sum(axis=(1, 2)), 1, atol=1e-6)
    assert p[0, EVENTS.index('field_goal_made')].sum() == 0
    assert p[2, EVENTS.index('offense_touchdown')].sum() > 0


def raw_fixture():
    # Pull names/default types from a declared minimal raw schema, not downloaded data.
    flags = ['qb_dropback', 'qb_spike', 'qb_kneel', 'qb_scramble', 'two_point_attempt', 'rush_attempt',
             'penalty', 'incomplete_pass', 'sack', 'punt_blocked', 'touchback', 'own_kickoff_recovery',
             'interception', 'fumble_lost', 'safety', 'touchdown', 'defensive_two_point_conv',
             'defensive_extra_point_conv', 'play_deleted', 'out_of_bounds', 'complete_pass']
    records = []
    for play_id, play_type, y, offense, defense, desc in [
        (1, 'kickoff', 35, 'SEA', 'DEN', 'kickoff'),
        (2, 'no_play', 73, 'SEA', 'DEN', 'PENALTY False Start - No Play'),
        (3, 'run', 78, 'SEA', 'DEN', 'left tackle'),
        (4, 'run', 75, 'SEA', 'DEN', 'QB scrambles'),
        (5, 'no_play', 70, 'SEA', 'DEN', 'pass incomplete PENALTY offsetting - No Play'),
    ]:
        row = dict.fromkeys(flags, 0.)
        row.update(game_id='2024_01_DEN_SEA', play_id=play_id, play_type=play_type, yardline_100=y,
                   posteam=offense, defteam=defense, desc=desc, season=2024, game_half='Half1',
                   yards_gained=3., return_yards=27., kick_distance=65., shotgun=0., temp=60., wind=4.,
                   roof='outdoors', surface='grass', td_team=None, fumbled_1_team=None,
                   penalty_team=offense, penalty_yards=5., penalty_type='False Start',
                   time_of_day='2024-01-01T10:00:00Z', end_clock_time='2024-01-01T10:00:05Z',
                   field_goal_result=None, extra_point_result=None, two_point_conv_result=None)
        records.append(row)
    records[1]['penalty'] = 1
    records[3]['qb_dropback'] = 1
    records[3]['qb_scramble'] = 1
    records[4]['penalty'] = np.nan
    p = pd.DataFrame(records)
    participation = pd.DataFrame({'nflverse_game_id': p.game_id, 'play_id': p.play_id,
                                   'offense_formation': 'SHOTGUN', 'offense_personnel': '1 RB, 1 TE, 3 WR',
                                   'defense_personnel': '4 DL, 2 LB, 5 DB', 'defenders_in_box': 6})
    return p, participation


def test_next_spot_stops_before_subsequent_false_start_and_scramble_action():
    p, participation = raw_fixture()
    data, audit = prepare_season(p, participation)
    kick = data[data.play_id.eq(1)].iloc[0]
    assert kick.posteam == 'DEN' and kick.yardline_100 == 65
    assert kick.ball_displacement == 38  # SEA27, before false start moves it to SEA22.
    assert data.loc[data.play_id.eq(4), 'action'].item() == 'dropback'
    assert data.loc[data.play_id.eq(5), 'event'].item() == 'penalty'
    assert data.live_seconds.eq(5).all()
    assert audit['unassigned_penalty_rows'] == 1
    assert 'down' not in FEATURES and 'ydstogo' not in FEATURES and 'game_seconds_remaining' not in FEATURES


def test_next_spot_does_not_cross_halftime_and_duplicate_join_rejected():
    p, participation = raw_fixture()
    p.loc[p.play_id.ge(2), 'game_half'] = 'Half2'
    data, _ = prepare_season(p, participation)
    kick = data[data.play_id.eq(1)].iloc[0]
    assert not kick.displacement_observed
    with pytest.raises(ValueError, match='Duplicate participation'):
        prepare_season(p, pd.concat([participation, participation.iloc[:1]]))


def test_support_normalization_is_idempotent():
    frame = prepared().iloc[:6]
    p = np.random.default_rng(1).random((6, len(EVENTS), N_BINS))
    first = normalize(p.copy(), frame)
    np.testing.assert_allclose(first, normalize(first.copy(), frame))


def test_personnel_notation_is_stable_across_sources():
    model = Heads(FEATURES, 'lightgbm', {'n_estimators': 1}, normalize_personnel=True)
    frame = prepared().iloc[:2].copy()
    frame['offense_personnel'] = ['1 RB, 1 TE, 3 WR', '1 C, 2 G, 1 QB, 1 RB, 2 T, 1 TE, 3 WR']
    frame['defense_personnel'] = ['4 DL, 2 LB, 5 DB', '3 CB, 2 DE, 2 DT, 1 FS, 1 ILB, 1 OLB, 1 SS']
    frame['offense_formation'] = ['EMPTY', 'SHOTGUN']
    frame['shotgun'] = 1
    result = model.physical(frame)
    assert result.offense_personnel.nunique() == 1
    assert result.defense_personnel.nunique() == 1
    assert result.offense_formation.eq('SHOTGUN').all()
    frame.loc[frame.index[0], 'defense_personnel'] = 'unknown'
    assert model.physical(frame).defense_personnel.iloc[0] == 'unknown'


class FixedEventModel:
    features = FEATURES

    def __init__(self, event):
        self.event = event

    def predict_joint(self, frame):
        p = np.zeros((len(frame), len(EVENTS), N_BINS))
        p[:, EVENTS.index(self.event), 5] = 1
        return p


def test_try_phase_ends_on_failure_and_extreme_fg_placement_is_unresolved():
    train = prepared()
    for action, event in [('extra_point', 'extra_point_missed'), ('two_point_run', 'try_failure')]:
        kernel = Kernel(FixedEventModel(event), train, 'synthetic')
        result = kernel.sample({'action': action, 'yardline_100': 2}, seed=1)[0]
        assert result['physical_possession'] == 'scoring_phase'
    kernel = Kernel(FixedEventModel('field_goal_missed'), train, 'synthetic')
    result = kernel.sample({'action': 'field_goal', 'yardline_100': 99}, seed=1)[0]
    assert result['ball_displacement'] is None
    assert result['requires_rule_resolution']


def test_cache_rejects_changed_training_implementation(tmp_path):
    from football_transition.predictive import models
    from football_transition.predictive.tracking import digest
    from football_transition.predictive.train import cache_implementation_matches
    current = digest(__import__('pathlib').Path(models.__file__))
    manifest = {'code': {'files': [{'path': 'src/football_transition/predictive/models.py', 'sha256': current}]}}
    assert cache_implementation_matches(tmp_path, manifest, 'dataset')
    manifest['code']['files'][0]['sha256'] = 'different-implementation'
    assert not cache_implementation_matches(tmp_path, manifest, 'dataset')


def test_rollout_forecast_cache_reuses_probabilities_without_repeating_random_draws():
    train = prepared()
    model = FixedEventModel('advance')
    original = model.predict_joint
    calls = []

    def counted(frame):
        calls.append(len(frame))
        return original(frame)

    model.predict_joint = counted
    kernel = Kernel(model, train, 'synthetic')
    context = {'action': 'run', 'yardline_100': 50}
    rng = np.random.default_rng(42)
    first = kernel.sample(context, n=5, rng=rng)
    second = kernel.sample(context, n=5, rng=rng)
    assert calls == [1]
    assert [s['event'] for s in first + second] == ['advance'] * 10
    assert [s['source'] for s in first] != [s['source'] for s in second]


def test_game_clock_targets_exclude_huddle_time_and_period_censoring():
    from football_transition.predictive.timing import COLUMNS, clock_marks
    raw = pd.DataFrame(0., index=range(7), columns=COLUMNS)
    raw['game_id'] = 'g'
    raw['play_id'] = np.arange(7)
    raw['qtr'] = 1
    raw['play_type'] = ['run', 'pass', 'kickoff', 'punt', 'run', 'extra_point', 'run']
    raw['quarter_seconds_remaining'] = [900, 860, 855, 850, 0, 0, 0]
    raw['field_goal_result'] = None
    raw.loc[1, 'incomplete_pass'] = 1
    result = clock_marks(raw)
    assert pd.isna(result.measured_game_clock_seconds.iloc[0])
    assert result.measured_game_clock_seconds.iloc[1] == 5
    assert result.measured_game_clock_seconds.iloc[2] == 5
    assert pd.isna(result.measured_game_clock_seconds.iloc[3])
    assert result.measured_game_clock_seconds.iloc[5] == 0


def test_completed_head_checkpoints_resume_and_change_identity_with_data(tmp_path, monkeypatch):
    from lightgbm import LGBMClassifier
    train = prepared()
    params = {'n_estimators': 2, 'num_leaves': 4, 'min_child_samples': 2}
    model = Heads(['action', 'yardline_100'], 'lightgbm', params).fit(train, checkpoint_root=tmp_path)
    expected = model.predict_joint(train.iloc[:6])
    original_fit = LGBMClassifier.fit

    def unexpected_fit(*args, **kwargs):
        raise AssertionError('Completed head should be loaded, not fitted')

    monkeypatch.setattr(LGBMClassifier, 'fit', unexpected_fit)
    restored = Heads(['action', 'yardline_100'], 'lightgbm', params).fit(train, checkpoint_root=tmp_path)
    assert restored.checkpoint_key == model.checkpoint_key
    np.testing.assert_allclose(expected, restored.predict_joint(train.iloc[:6]))
    monkeypatch.setattr(LGBMClassifier, 'fit', original_fit)
    changed = train.copy()
    changed.loc[changed.index[0], 'yardline_100'] = 49
    fresh = Heads(['action', 'yardline_100'], 'lightgbm', params).fit(changed, checkpoint_root=tmp_path)
    assert fresh.checkpoint_key != model.checkpoint_key
