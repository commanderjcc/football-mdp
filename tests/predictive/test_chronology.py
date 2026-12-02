import numpy as np
import pandas as pd
import pytest

from football_transition.predictive.chronology import order_plays
from football_transition.predictive.data import prepare_season
from football_transition.predictive.timing import clock_marks

from .test_transitions import raw_fixture


def test_endpoint_and_clock_follow_order_sequence_not_play_id():
    raw, participation = raw_fixture()
    raw['order_sequence'] = np.arange(len(raw))
    # Kickoff, then receiving team official spot, then later run. IDs deliberately disagree.
    raw['play_id'] = [10, 30, 20, 40, 50]
    participation['play_id'] = raw.play_id
    raw['extra_point_attempt'] = 0
    raw['qtr'] = 1
    raw['quarter_seconds_remaining'] = [900, 895, 860, 850, 840]
    prepared, audit = prepare_season(raw, participation)
    assert prepared.loc[prepared.play_id.eq(10), 'ball_displacement'].item() == 38
    assert clock_marks(raw).set_index('play_id').loc[10, 'measured_game_clock_seconds'] == 5
    assert audit['chronology']['positions_different_from_play_id_sort'] == 2


def test_missing_sequence_falls_back_for_whole_game_only():
    raw = pd.DataFrame({'game_id': ['a', 'a', 'a', 'b', 'b'], 'play_id': [30, 10, 20, 20, 10],
                        'order_sequence': [2, np.nan, 1, 2, 1]})
    ordered, audit = order_plays(raw)
    assert ordered.play_id.tolist() == [30, 10, 20, 10, 20]
    assert audit['source_order_fallback_games'] == ['a']
    assert audit['source_order_fallback_rows'] == 3


def test_duplicate_sequence_ties_keep_source_rows_and_keys_are_unique():
    raw = pd.DataFrame({'game_id': ['a'] * 3, 'play_id': [30, 10, 20], 'order_sequence': [1, 1, 2]})
    ordered, audit = order_plays(raw)
    assert ordered.play_id.tolist() == [30, 10, 20]
    assert audit['duplicate_sequence_rows'] == 2
    assert audit['duplicate_sequence_groups'] == 1
    with pytest.raises(ValueError, match='Duplicate'):
        order_plays(pd.concat([raw, raw.iloc[:1]]))
    raw.loc[0, 'game_id'] = None
    with pytest.raises(ValueError, match='Missing'):
        order_plays(raw)


def test_absent_nonnumeric_and_infinite_sequence_are_audited():
    raw = pd.DataFrame({'game_id': ['a'] * 3, 'play_id': [30, 10, 20],
                        'order_sequence': ['bad', np.inf, '1']})
    ordered, audit = order_plays(raw)
    assert ordered.play_id.tolist() == [30, 10, 20]
    assert audit['missing_or_invalid_sequence_rows'] == 2
    assert audit['nonnumeric_sequence_rows'] == 1
    assert order_plays(raw.drop(columns='order_sequence'))[0].play_id.tolist() == [30, 10, 20]


def test_numeric_strings_are_sorted_numerically_not_lexically():
    raw = pd.DataFrame({'game_id': ['a'] * 3, 'play_id': [30, 20, 10], 'order_sequence': ['10', '2', '1']})
    ordered, audit = order_plays(raw)
    assert ordered.play_id.tolist() == [10, 20, 30]
    assert not audit['source_order_fallback_games']


def test_known_superseded_default_inference_is_blocked(tmp_path, monkeypatch, capsys):
    from football_transition.predictive.sample_cli import main
    status = tmp_path / 'reports/chronology-v3/supersession.json'
    status.parent.mkdir(parents=True)
    status.write_text('{}')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['football-sample', '--context', '{"action":"run","yardline_100":50}'])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert 'superseded' in capsys.readouterr().err


def test_new_legacy_training_requires_historical_source(tmp_path, monkeypatch):
    from football_transition.predictive.train import main
    manifest = tmp_path / 'data/processed/manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"recipe":{"version":1}}')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['football-train', 'search'])
    with pytest.raises(ValueError, match='superseded'):
        main()


def test_kernel_timing_reader_supports_absent_sequence_column(tmp_path):
    from football_transition.predictive.data import MINIMAL
    from football_transition.predictive.models import Empirical
    from football_transition.predictive.sampling import Kernel
    raw, participation = raw_fixture()
    raw['extra_point_attempt'] = 0
    raw['qtr'] = 1
    raw['quarter_seconds_remaining'] = [900, 895, 860, 850, 840]
    raw.to_parquet(tmp_path / 'play_by_play_2024.parquet', index=False)
    train, _ = prepare_season(raw, participation)
    kernel = Kernel(Empirical(MINIMAL).fit(train), train, 'test', raw_root=tmp_path)
    assert kernel.donors.loc[kernel.donors.play_id.eq(1), 'measured_game_clock_seconds'].item() == 5
