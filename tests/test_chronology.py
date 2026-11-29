import numpy as np
import pandas as pd
import pytest
from test_transitions import raw_fixture

from football_transition.chronology import order_plays
from football_transition.data import prepare_season
from football_transition.timing import clock_marks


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
