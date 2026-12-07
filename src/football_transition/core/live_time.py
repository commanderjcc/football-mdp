"""Per-play live time (snap to dead ball) from nflverse UTC timestamps, 2022+.

``end_clock_time - time_of_day`` is recorded on every scrimmage play, including
plays where the clock keeps running, so unlike next-row game-clock differences
it excludes between-play runoff. ``reports/live-play-timing/results.md``
validates it against game-clock differences, Big Data Bowl tracking and
obvious-timeout reactions; ``LABEL_DEFINITION`` states the resulting policy.

Outputs per play-by-play row (chronologically ordered):

- ``live_seconds``: timestamp live time where ``live_label_status == 'ok'``.
- ``game_clock_seconds``: game-clock time the play consumes: ``live_seconds``
  capped at the clock remaining at the snap, and 0 on tries.
- ``clock_restart`` / ``clock_running_at_dead``: clock state at the dead ball
  from NFL Rule 4 as a function of the outcome, in ``rules.ClockRestart`` terms.
  ``ready`` stops the clock at the dead ball until the ready-for-play signal.
- ``nullified_snap``: a no-play penalty row with evidence of a live snap.
- ``timeout_before``: a charged team timeout between the previous snap's dead
  ball and this snap, carrying across dead-ball fouls and counting nullified snaps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .chronology import order_plays

SNAP_PLAY_TYPES = frozenset({'pass', 'run', 'punt', 'kickoff', 'field_goal', 'extra_point',
                             'qb_kneel', 'qb_spike'})
PRE_SNAP_FOULS = r'False Start|(?:Defensive )?Delay of Game|Encroachment|Neutral Zone Infraction|Disconcerting Signals'
POSSIBLE_PRE_SNAP_FOULS = r'Defensive Offside|(?:Defensive|Offensive) Too Many Men on Field|Illegal Substitution'
MAX_LIVE_SECONDS = 30.0

LABEL_DEFINITION = {
    'live_seconds': 'end_clock_time minus time_of_day (UTC, 1/30 s resolution) on a clean scrimmage '
                    'snap (run, pass, sack, scramble, kneel, spike, punt, field goal); only where '
                    "live_label_status == 'ok'. Not available before 2022 (no end_clock_time).",
    'game_clock_seconds': "min(live_seconds, quarter clock at snap) on 'ok' rows; 0 on tries.",
    'exclusions': 'see STATUS_ORDER; first matching reason is reported',
    'clock_restart': "rules.ClockRestart at the dead ball: 'snap' (stopped until the next snap), "
                     "'ready' (stopped, restarts on the ready-for-play signal: out of bounds outside the "
                     "last 2:00 of the first half / last 5:00 of the second half), 'running'. "
                     'Missing where penalties or unknown timing make the rule ambiguous.',
    'clock_running_at_dead': "True only for clock_restart == 'running', missing if restart is unknown.",
    'timeout_before': 'A charged team timeout assigned to the next snap in the same quarter: a "Timeout #n" '
                      'row or a timeout charged after a snap or no-play penalty (unsuccessful challenge). '
                      'Dead-ball fouls leave the timeout pending. A no-play penalty can consume it '
                      'with described action, a plausible snap-to-end duration, or declined '
                      'defensive offside on a penalty-only field-goal record.',
    'sources': ['https://nflreadr.nflverse.com/articles/dictionary_pbp.html',
                'https://operations.nfl.com/the-rules/nfl-rulebook/ (Rule 4, Sections 3-4)'],
}

# Ordered: the first matching reason is reported.
STATUS_ORDER = [
    ('not_a_snap', 'timeout, end-of-period, administrative or no-play records'),
    ('try', 'extra point / two-point try: no game clock runs'),
    ('kickoff', 'free kick: game clock starts on the touch, not the kick'),
    ('deleted_or_aborted', 'play_deleted or aborted_play'),
    ('penalty', 'any penalty flag on the play (clock administration and live time unreliable)'),
    ('replay_review', 'replay review or coach challenge'),
    ('missing_timestamp', 'time_of_day or end_clock_time missing'),
    ('nonpositive_duration', 'end_clock_time <= time_of_day'),
    ('implausible_duration', f'duration above {MAX_LIVE_SECONDS:.0f} s'),
    ('ok', 'usable live-time label'),
]


def _timestamp(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors='coerce', utc=True, format='ISO8601')


def _flag(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(False, index=frame.index)
    return pd.to_numeric(frame[column], errors='coerce').eq(1).fillna(False).astype(bool)


def _text(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series('', index=frame.index)
    return frame[column].fillna('').astype(str)


def timeout_records(p: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(standalone timeout row, timeout charged on a play record after that play).

    Standalone rows read "Timeout #n by ..."; a timeout charged on a play record
    (snap or no-play penalty) is an unsuccessful challenge charged after it.
    """
    desc = _text(p, 'desc')
    standalone = desc.str.match(r'\s*Timeout #\d', na=False) | (_flag(p, 'timeout') & p.play_type.isna())
    charged = _flag(p, 'timeout') & ~standalone & (p.play_type.isin(SNAP_PLAY_TYPES) | p.play_type.eq('no_play'))
    return standalone, charged


def live_time_labels(raw: pd.DataFrame) -> pd.DataFrame:
    p, _ = order_plays(raw)
    play_type = p.play_type
    desc = _text(p, 'desc')
    snap = play_type.isin(SNAP_PLAY_TYPES)
    penalty = _flag(p, 'penalty') | desc.str.contains(r'PENALTY|offsetting', case=False, regex=True)
    penalty_type = _text(p, 'penalty_type').str.strip()
    start, end = _timestamp(p.time_of_day), _timestamp(p.end_clock_time)
    seconds = (end - start).dt.total_seconds()
    valid = seconds.where(seconds.gt(0) & seconds.le(MAX_LIVE_SECONDS))
    description_opening = r'^\s*(?:\([^)]*\)\s*)*(?:.*? reported in as eligible\.\s*)?'
    penalty_opening = rf'{description_opening}PENALTY on [^,]+,\s*'
    pre_snap = (
        penalty_type.str.fullmatch(PRE_SNAP_FOULS, case=False)
        | desc.str.contains(rf'\bPENALTY on [^,]+,\s*(?:{PRE_SNAP_FOULS})\b', case=False)
        | desc.str.match(rf'{penalty_opening}(?:{POSSIBLE_PRE_SNAP_FOULS})\b', case=False)
    )
    # A formation note or penalty flag alone does not establish a snap. Some
    # nullified kicks are described only as a foul but still have live timing.
    describes_snap = desc.str.match(
        rf'{description_opening}(?:two-point conversion attempt\.\s*|QB change to \S+\.\s*)?'
        r'(?:\d+-\S+\s+(?!\s|reported in as eligible)\S|direct snap\b|pass incomplete\b|lateral\b)',
        case=False,
    )
    # In 2023 HOU–CAR the kick has no end timestamp or action text. The
    # penalty-only field-goal record includes the declined defensive offside.
    declined_offside_on_kick = desc.str.contains(
        r'\(Field Goal formation\)\s+PENALTY\b.*\bPenalty on [^,]+,\s*Defensive Offside,\s*declined\b',
        case=False,
    )
    nullified_snap = (play_type.isin(['no_play']) & (penalty | penalty_type.ne('')) & ~pre_snap
                      & (describes_snap | declined_offside_on_kick | valid.notna()))
    standalone_timeout, charged_after = timeout_records(p)
    timeout_recipient = (snap | nullified_snap) & ~standalone_timeout
    # Timeouts after snap k or before snap k+1 belong to snap k+1
    # (a timeout before a period ends does not carry over to the next period's first snap).
    ordinal = timeout_recipient.astype(int).groupby(p.game_id, sort=False).cumsum()
    target = (ordinal + 1).where(standalone_timeout | charged_after)
    events = pd.DataFrame({'game_id': p.game_id, 'target': target, 'qtr': p.qtr,
                           'team': p.get('timeout_team', pd.Series(None, index=p.index))}).dropna(
        subset=['target'])
    events = events.groupby(['game_id', 'target', 'qtr'], sort=False).team.agg(
        lambda teams: ','.join(dict.fromkeys(str(t) for t in teams if pd.notna(t))))
    lookup = pd.MultiIndex.from_arrays([p.game_id, ordinal.astype(float), p.qtr])
    hit = lookup.isin(events.index) & timeout_recipient.to_numpy()
    timeout_team = pd.Series(events.reindex(lookup).to_numpy(), index=p.index).where(hit)

    remaining = pd.to_numeric(p.quarter_seconds_remaining, errors='coerce')
    tries = play_type.eq('extra_point') | _flag(p, 'two_point_attempt')
    review = _flag(p, 'replay_or_challenge') | desc.str.contains(
        r'challenged|replay official|review', case=False, regex=True)
    conditions = {
        'not_a_snap': ~snap,
        'try': tries,
        'kickoff': play_type.eq('kickoff'),
        'deleted_or_aborted': _flag(p, 'play_deleted') | _flag(p, 'aborted_play'),
        'penalty': penalty,
        'replay_review': review,
        'missing_timestamp': start.isna() | end.isna(),
        'nonpositive_duration': seconds.le(0),
        'implausible_duration': seconds.gt(MAX_LIVE_SECONDS),
    }
    status = np.select([c.to_numpy(dtype=bool, na_value=False) for c in conditions.values()],
                       list(conditions), default='ok')
    ok = status == 'ok'
    live = seconds.where(ok)
    game_clock = np.minimum(live, remaining).where(ok)
    game_clock = game_clock.mask(tries & snap, 0.0)

    restart, reason = clock_restart(p, valid, remaining, tries=tries, penalty=penalty)
    out = p[['game_id', 'play_id', 'season', 'qtr', 'quarter_seconds_remaining', 'play_type']].copy()
    out['timestamp_seconds'] = seconds
    out['live_seconds'] = live
    out['game_clock_seconds'] = game_clock
    out['live_label_status'] = status
    out['clock_restart'] = restart
    out['clock_stop_reason'] = reason
    out['clock_running_at_dead'] = pd.array(
        np.where(pd.isna(restart), None, restart == 'running'), dtype='boolean')
    out['nullified_snap'] = nullified_snap
    out['timeout_before'] = hit
    out['timeout_before_team'] = timeout_team
    out['timeout_after_play'] = charged_after
    return out


def clock_restart(p: pd.DataFrame, seconds: pd.Series, remaining: pd.Series, *, tries: pd.Series,
                  penalty: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """NFL Rule 4 clock status at the dead ball, as (rules.ClockRestart, reason).

    Uses the timestamp duration only to place the dead ball on the game clock
    (two-minute warning, 2:00/5:00 windows, expiry). The snap clock has whole-second
    resolution, so plays ending within about 1 s of a boundary can fall on either
    side. Overtime is treated like the fourth quarter (5:00 window, two-minute
    warning); the 2022-2025 runoff check supports the window.
    """
    play_type = p.play_type
    qtr = pd.to_numeric(p.qtr, errors='coerce')
    snap = play_type.isin(SNAP_PLAY_TYPES)
    dead_clock = remaining - seconds.clip(lower=0)
    score = (_flag(p, 'touchdown') | _flag(p, 'safety') | p.get('field_goal_result', pd.Series(
        index=p.index)).eq('made'))
    possession = (_flag(p, 'interception') | _flag(p, 'fumble_lost') | _flag(p, 'fourth_down_failed') |
                  play_type.isin(['punt', 'field_goal']))
    incomplete = _flag(p, 'incomplete_pass') | play_type.eq('qb_spike')
    # A loose ball out of bounds restarts on the ready signal even inside the windows (Rule 4-3);
    # only a runner out of bounds stops the clock until the snap there.
    fumble_out = _flag(p, 'fumble_out_of_bounds')
    out_of_bounds = _flag(p, 'out_of_bounds') & ~fumble_out
    limit = pd.Series(np.select([qtr.isin([2]), qtr.isin([4, 5])], [120, 300], default=np.nan), index=p.index)
    window = dead_clock.le(limit) | remaining.le(limit)  # dead-ball clock <= snap clock
    warning_quarter = qtr.isin([2, 4, 5])
    crosses_warning = warning_quarter & remaining.gt(120) & dead_clock.le(120)
    # Without a duration, the 2:00 crossing / window / expiry is unknown near those boundaries.
    unknown = seconds.isna() & ((warning_quarter & remaining.between(120, 120 + MAX_LIVE_SECONDS,
                                                                    inclusive='right')) |
                                (out_of_bounds & remaining.gt(limit) &
                                 remaining.le(limit + MAX_LIVE_SECONDS)) |
                                remaining.le(MAX_LIVE_SECONDS))
    rules = [
        (~snap, '', 'not_a_snap'),
        (tries, 'snap', 'try'),
        (penalty, '', 'penalty'),
        (play_type.eq('kickoff'), 'snap', 'kickoff'),
        (score, 'snap', 'score'),
        (possession, 'snap', 'change_of_possession'),
        (incomplete, 'snap', 'incomplete_pass'),
        (unknown, '', 'unknown_dead_ball_clock'),
        (dead_clock.le(0), 'snap', 'period_expired'),
        (crosses_warning, 'snap', 'two_minute_warning'),
        (fumble_out, 'ready', 'fumble_out_of_bounds_restart_on_ready'),
        (out_of_bounds & window, 'snap', 'out_of_bounds_in_window'),
        (out_of_bounds, 'ready', 'out_of_bounds_restart_on_ready'),
    ]
    masks = [c.to_numpy(dtype=bool, na_value=False) for c, _, _ in rules]
    restart = np.select(masks, [r for _, r, _ in rules], default='running')
    reason = np.select(masks, [s for _, _, s in rules], default='in_bounds')
    restart = np.where(restart == '', None, restart).astype(object)
    return restart, reason
