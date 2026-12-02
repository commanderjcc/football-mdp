"""Game-clock labels observable from play-by-play on plays whose outcome stops the clock.

On those plays the clock difference to the next record is the snap-to-dead-ball
time. Running-clock plays mix in between-play runoff, so they are left unlabeled.
No timestamp-to-game-clock imputation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .chronology import order_plays

LABEL_DEFINITION = {
    'game_clock_seconds': 'Observed within-quarter game-clock difference to immediate next ordered raw row, '
                          'only on a clean played record whose outcome guarantees a stopped clock; '
                          'next clock strictly positive; both readings within0..900, nonnegative integer difference. '
                          'Zero readings retained at source resolution. No arbitrary40-second upper cap.',
    'rule_zero': 'Extra-point and two-point try actions have deterministic game-clock consumption0; '
                 'separate branch, never pooled with learned timing observations.',
    'utc_interval_seconds': 'Untruncated UTC end_clock_time minus time_of_day. Source dictionary does not '
                            'establish these are exact snap/whistle endpoints. Audit proxy only, not live-duration truth.',
    'elapsed_live_seconds': 'Not independently identified by these source fields; unavailable, never filled from game-clock labels.',
    'between_play_runoff': 'Controller/rules responsibility; unmodeled and not inferred from ordinary between-row clocks.',
    'clock_stop': 'Incomplete forward pass, explicit turnover/scoring, free kick, positive-distance punt, '
                  'or made/missed field goal. Blocked kicks excluded. NFL Rule4 §§3–4.',
    'exclusions': 'Unknown prepared action, penalties/offsetting text or flag, no-play records, replay/review, '
                  'deleted/aborted plays, non-stop outcomes, missing/out-of-range clocks, quarter changes, '
                  'next clock0 (period-end censoring), negative/noninteger difference.',
    'boundary': 'Conditional on clean, uncensored, observable played-record cohort. Missingness/censoring '
                'may be informative; not a full action-level duration law or penalty exposure model.',
    'sources': ['https://nflreadr.nflverse.com/articles/dictionary_pbp.html',
                'https://operations.nfl.com/the-rules/nfl-rulebook/'],
}


def evidence(raw: pd.DataFrame, prepared: pd.DataFrame) -> pd.DataFrame:
    p, _ = order_plays(raw)
    key = ['game_id', 'play_id']
    columns = key + ['action', 'event', 'yardline_100', 'kickoff_touchback_spot', 'yard_bin']
    p = p.merge(prepared[columns].rename(columns={'event': 'mechanism_event',
                                                 'yardline_100': 'actor_yardline_100'}),
                on=key, how='left', validate='one_to_one', sort=False)
    # Prepared already has action only after retaining observed/recoverable called families.
    next_clock = p.groupby('game_id', sort=False).quarter_seconds_remaining.shift(-1)
    next_quarter = p.groupby('game_id', sort=False).qtr.shift(-1)
    current = pd.to_numeric(p.quarter_seconds_remaining, errors='coerce')
    delta = current - next_clock
    start = pd.to_datetime(p.time_of_day, errors='coerce', utc=True)
    end = pd.to_datetime(p.end_clock_time, errors='coerce', utc=True)
    utc = (end - start).dt.total_seconds()
    text = p.desc.fillna('')
    penalty = p.penalty.eq(1) | text.str.contains('penalt|offsetting', case=False, regex=True)
    review = p.replay_or_challenge.eq(1) | text.str.contains('challeng|replay|review', case=False, regex=True)
    block = p.punt_blocked.eq(1) | p.field_goal_result.eq('blocked')
    invalid_play = p.play_deleted.eq(1) | p.aborted_play.eq(1)
    clean = ~penalty & ~review & ~invalid_play & ~p.play_type.eq('no_play') & p.action.notna()
    tries = p.action.isin(['extra_point', 'two_point_run', 'two_point_pass'])
    punt_crossed = p.play_type.eq('punt') & p.kick_distance.gt(0)
    stopped = (p.incomplete_pass.eq(1) | p.interception.eq(1) | p.fumble_lost.eq(1) |
               p.touchdown.eq(1) | p.safety.eq(1) | p.play_type.eq('kickoff') | punt_crossed |
               (p.play_type.eq('field_goal') & p.field_goal_result.isin(['made', 'missed'])))
    valid = (clean & ~tries & ~block & stopped & p.qtr.eq(next_quarter) & next_clock.gt(0) &
             current.between(0, 900) & next_clock.between(0, 900) & delta.ge(0) &
             np.isclose(delta, np.rint(delta), equal_nan=False))
    reason = np.select([p.action.isna(), tries, ~clean, block, ~stopped, ~p.qtr.eq(next_quarter),
                        next_clock.le(0), ~(current.between(0, 900) & next_clock.between(0, 900)),
                        delta.lt(0), ~np.isclose(delta, np.rint(delta), equal_nan=False)],
                       ['unknown_action', 'rule_zero_try', 'penalty_review_deleted_aborted_or_no_play',
                        'blocked_kick', 'clock_not_guaranteed_stopped', 'quarter_boundary_or_no_next_row',
                        'period_end_censoring', 'missing_or_invalid_clock', 'negative_clock_change',
                        'noninteger_clock_change'], default='observed_rule_stop')
    out = p[key + ['season', 'action', 'mechanism_event', 'actor_yardline_100', 'kickoff_touchback_spot']].copy()
    out['game_clock_seconds'] = delta.where(valid)
    out['clock_label_status'] = reason
    out['rule_zero'] = tries
    out['clean_mechanism'] = clean
    out['punt_crossed_los'] = punt_crossed
    out['rule_stop_evidence'] = stopped & ~block
    out['utc_interval_seconds'] = utc
    out['elapsed_live_seconds'] = np.nan
    out['between_play_runoff'] = np.nan
    return out
