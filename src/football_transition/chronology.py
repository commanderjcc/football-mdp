"""NFL order_sequence chronology, with deterministic source-order fallbacks."""
from __future__ import annotations

import numpy as np
import pandas as pd

POLICY = {
    'primary': 'NFL order_sequence, numeric and finite, independently within each game',
    'ties': 'Retain all distinct game/play keys; stable original source-row order within equal sequence values',
    'missing': 'If any sequence is missing/nonfinite/nonnumeric in a game, retain source order for that entire game',
    'keys': 'Reject missing game/play identifiers and duplicate game/play keys before deriving adjacency',
    'not_used': 'Never use play_id or game-clock values as chronology substitutes',
    'source': 'https://raw.githubusercontent.com/nflverse/nflreadr/main/data-raw/dictionary_pbp.csv',
}


def order_plays(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if raw[['game_id', 'play_id']].isna().any().any():
        raise ValueError('Missing play-by-play game/play identifiers')
    if raw.duplicated(['game_id', 'play_id']).any():
        raise ValueError('Duplicate play-by-play keys')
    p = raw.copy()
    source = np.arange(len(p))
    original_sequence = p.get('order_sequence', pd.Series(np.nan, index=p.index))
    numeric = pd.to_numeric(original_sequence, errors='coerce')
    valid = numeric.notna() & np.isfinite(numeric)
    complete = valid.groupby(p.game_id, sort=False).transform('all')
    sequence = numeric.where(valid)
    tie = p.assign(_sequence=sequence).duplicated(['game_id', '_sequence'], keep=False) & valid
    fallback = sorted(p.loc[~complete, 'game_id'].astype(str).unique().tolist())
    # New numeric keys have the same length/index as the input even with duplicate DataFrame indexes.
    ordered = p.assign(_chronology_source_row=source,
                       _chronology_key=np.where(complete, numeric, source)).sort_values(
        ['game_id', '_chronology_key', '_chronology_source_row'], kind='stable')
    play_id_order = p.assign(_chronology_source_row=source).sort_values(['game_id', 'play_id'], kind='stable')
    differs = ordered._chronology_source_row.to_numpy() != play_id_order._chronology_source_row.to_numpy()
    audit = {'policy': POLICY, 'raw_rows': len(p), 'games': int(p.game_id.nunique()),
             'missing_or_invalid_sequence_rows': int((~valid).sum()),
             'nonnumeric_sequence_rows': int((original_sequence.notna() & numeric.isna()).sum()),
             'duplicate_sequence_rows': int(tie.sum()),
             'duplicate_sequence_groups': int(p.loc[tie].assign(_sequence=sequence.loc[tie])
                                                .groupby(['game_id', '_sequence'], dropna=False).ngroups),
             'source_order_fallback_games': fallback,
             'source_order_fallback_rows': int((~complete).sum()),
             'positions_different_from_play_id_sort': int(differs.sum())}
    ordered = ordered.drop(columns=['_chronology_key', '_chronology_source_row']).reset_index(drop=True)
    return ordered, audit
