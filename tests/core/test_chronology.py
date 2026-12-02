import numpy as np
import pandas as pd
import pytest

from football_transition.core.chronology import order_plays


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
