"""Target-only clock labels where NFL rules prevent between-play runoff."""
from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ['game_id', 'play_id', 'qtr', 'quarter_seconds_remaining', 'play_type', 'penalty',
           'incomplete_pass', 'interception', 'fumble_lost', 'touchdown', 'safety',
           'punt_blocked', 'kick_distance', 'field_goal_result', 'extra_point_attempt', 'two_point_attempt']


def clock_marks(raw: pd.DataFrame) -> pd.DataFrame:
    p = raw.sort_values(['game_id', 'play_id'], kind='stable').copy()
    if p.duplicated(['game_id', 'play_id']).any():
        raise ValueError('Duplicate raw timing keys')
    next_clock = p.groupby('game_id', sort=False).quarter_seconds_remaining.shift(-1)
    next_quarter = p.groupby('game_id', sort=False).qtr.shift(-1)
    elapsed = p.quarter_seconds_remaining - next_clock
    tries = p.extra_point_attempt.eq(1) | p.two_point_attempt.eq(1) | p.play_type.eq('extra_point')
    kick_stop = (p.play_type.eq('kickoff') | (p.play_type.eq('punt') & p.kick_distance.gt(0)) |
                 (p.play_type.eq('field_goal') & p.field_goal_result.isin(['made', 'missed'])))
    stopped = (p.incomplete_pass.eq(1) | p.interception.eq(1) | p.fumble_lost.eq(1) |
               p.touchdown.eq(1) | p.safety.eq(1) | kick_stop)
    valid = (stopped & p.qtr.eq(next_quarter) & next_clock.gt(0) & elapsed.between(0, 40) &
             ~p.penalty.eq(1) & ~p.play_type.eq('no_play') &
             ~p.punt_blocked.eq(1) & ~p.field_goal_result.eq('blocked'))
    valid &= elapsed.ge(1) | p.play_type.eq('kickoff')
    result = p[['game_id', 'play_id']].copy()
    result['measured_game_clock_seconds'] = elapsed.where(valid)
    result['clock_label_source'] = np.where(valid, 'guaranteed_clock_stop', 'unavailable')
    result.loc[tries, 'measured_game_clock_seconds'] = 0.0
    result.loc[tries, 'clock_label_source'] = 'try_rule_zero'
    return result
