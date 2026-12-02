"""Validate the timestamp live-play label (football_transition.core.live_time).

Run from the repository root:  uv run python reports/live-play-timing/validate.py

Inputs (Git-ignored ``data/``): nflverse play-by-play 2021-2025, nflverse games
(referee), Big Data Bowl 2025 plays and tracking. Writes aggregate tables to
the tracked run under ``experiments/`` (``--dry-run``: ``data/live-play-timing/``);
``results.md`` reproduces them. No BDB row-level data leaves ``data/``/``experiments/``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from football_transition.core.chronology import order_plays
from football_transition.core.live_time import LABEL_DEFINITION, STATUS_ORDER, live_time_labels
from football_transition.tracking import Run, register_dataset

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
OUT = Path(__file__).resolve().parent
SEASONS = [2021, 2022, 2023, 2024, 2025]
BDB_WEEKS = range(1, 10)
# Tracking events that end the down. The dead ball is the LAST of these after the snap,
# so an interception or fumble return ends at its tackle / out of bounds / touchdown.
BDB_END_EVENTS = ['tackle', 'out_of_bounds', 'touchdown', 'pass_outcome_incomplete', 'pass_outcome_touchdown',
                  'autoevent_passinterrupted', 'qb_sack', 'qb_spike', 'safety', 'touchback']
# A slide or kneel starts the end of the down; used only when no event above follows the snap.
BDB_FALLBACK_END_EVENTS = ['qb_slide', 'qb_kneel']
BDB_MIN_CELL = 10  # Suppress BDB-derived cells smaller than this (competition terms: aggregates only).
BDB_SNAP_EVENTS = ['ball_snap', 'snap_direct']
RAW_COLUMNS = ['game_id', 'old_game_id', 'play_id', 'home_team', 'posteam', 'defteam', 'stadium', 'desc',
               'complete_pass', 'incomplete_pass', 'interception', 'fumble', 'fumble_lost', 'sack', 'touchdown',
               'safety', 'field_goal_result', 'out_of_bounds', 'qb_scramble', 'yards_gained', 'return_yards',
               'lateral_reception', 'lateral_rush', 'lateral_return', 'penalty', 'replay_or_challenge',
               'timeout', 'timeout_team', 'posteam_timeouts_remaining', 'defteam_timeouts_remaining',
               'score_differential', 'time_of_day', 'end_clock_time', 'week']


# ---------------------------------------------------------------- helpers

def summary(err: pd.Series) -> dict:
    err = err.dropna()
    if err.empty:
        return {'n': 0}
    q = err.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {'n': len(err), 'median': q[0.5], 'mean': err.mean(), 'mae': err.abs().mean(),
            'sd': err.std(), 'p05': q[0.05], 'p25': q[0.25], 'p75': q[0.75], 'p95': q[0.95],
            'within_0.5s': (err.abs() <= 0.5).mean(), 'within_1s': (err.abs() <= 1).mean(),
            'within_2s': (err.abs() <= 2).mean()}


def grouped(frame: pd.DataFrame, by, column: str, min_n: int = 1) -> pd.DataFrame:
    rows = {k: summary(g[column]) for k, g in frame.groupby(by, sort=True, dropna=False)}
    out = pd.DataFrame.from_dict(rows, orient='index')
    out.index.name = by if isinstance(by, str) else ', '.join(by)
    return out[out.n >= min_n]


def md(frame: pd.DataFrame, digits: int = 2) -> str:
    frame = frame.copy()
    frame.columns = [str(c) for c in frame.columns]
    for c in frame.columns:
        if c.startswith(('within', 'share', 'frac')):
            frame[c] = frame[c].map(lambda v: f'{v:.1%}' if pd.notna(v) else '')
        elif pd.api.types.is_float_dtype(frame[c]):
            frame[c] = frame[c].map(lambda v: f'{v:.{digits}f}' if pd.notna(v) else '')
    frame = frame.reset_index()
    cells = [[str(c) for c in frame.columns]] + [['' if pd.isna(v) else str(v) for v in row]
                                                  for row in frame.itertuples(index=False)]
    lines = ['| ' + ' | '.join(r) + ' |' for r in cells]
    lines.insert(1, '|' + '---|' * len(frame.columns))
    return '\n'.join(lines)


TABLES: list[tuple[str, str, str]] = []
METRICS: dict = {}


def table(key: str, title: str, frame: pd.DataFrame, note: str = '') -> None:
    TABLES.append((title, note, md(frame)))
    METRICS[key] = json.loads(frame.reset_index().to_json(orient='records', default_handler=str))


# ---------------------------------------------------------------- data

def load_pbp() -> pd.DataFrame:
    frames = []
    for season in SEASONS:
        raw = pd.read_parquet(DATA / f'raw/play_by_play_{season}.parquet')
        labels = live_time_labels(raw)
        ordered, _ = order_plays(raw)
        extra = ordered[[c for c in RAW_COLUMNS if c in ordered]]
        frame = labels.merge(extra, on=['game_id', 'play_id'], validate='one_to_one')
        frame['order'] = np.arange(len(frame))
        frames.append(frame)
    p = pd.concat(frames, ignore_index=True)
    games = pd.read_csv(DATA / 'external/nflverse_games.csv', usecols=['game_id', 'referee', 'stadium_id'])
    p = p.merge(games, on='game_id', how='left', validate='many_to_one')
    p['start'] = pd.to_datetime(p.time_of_day, errors='coerce', utc=True, format='ISO8601')
    p['end'] = pd.to_datetime(p.end_clock_time, errors='coerce', utc=True, format='ISO8601')
    g = p.groupby('game_id', sort=False)
    p['next_qtr'] = g.qtr.shift(-1)
    p['next_clock'] = g.quarter_seconds_remaining.shift(-1)
    p['next_play_type'] = g.play_type.shift(-1)
    p['next_desc'] = g.desc.shift(-1).fillna('')
    p['next_timeout_team'] = g.timeout_team.shift(-1)
    p['next_timeout'] = g.timeout.shift(-1).eq(1) & p.next_desc.str.match(r'\s*Timeout #\d')
    p['gc_next'] = (p.quarter_seconds_remaining - p.next_clock).where(p.qtr.eq(p.next_qtr))
    p['dead_clock'] = p.quarter_seconds_remaining - p.timestamp_seconds
    p['action'] = action(p)
    return p


def action(p: pd.DataFrame) -> pd.Series:
    """Coarse outcome classes used throughout the report."""
    run_like = p.play_type.eq('run') | p.qb_scramble.eq(1)
    rules = [
        (p.play_type.eq('qb_kneel'), 'kneel'),
        (p.play_type.eq('qb_spike'), 'spike'),
        (p.play_type.eq('punt'), 'punt'),
        (p.play_type.eq('field_goal'), 'field_goal'),
        (p.play_type.eq('kickoff'), 'kickoff'),
        (p.play_type.eq('extra_point'), 'extra_point'),
        (p.interception.eq(1), 'interception'),
        (p.fumble_lost.eq(1), 'fumble_lost'),
        (p.touchdown.eq(1) & run_like, 'run_touchdown'),
        (p.touchdown.eq(1), 'pass_touchdown'),
        (p.sack.eq(1), 'sack'),
        (p.incomplete_pass.eq(1), 'incomplete_pass'),
        (run_like & p.out_of_bounds.eq(1), 'run_out_of_bounds'),
        (run_like, 'run_inbounds'),
        (p.complete_pass.eq(1) & p.out_of_bounds.eq(1), 'completion_out_of_bounds'),
        (p.complete_pass.eq(1), 'completion_inbounds'),
    ]
    return pd.Series(np.select([c for c, _ in rules], [n for _, n in rules], default='other'), index=p.index)


def load_bdb() -> pd.DataFrame:
    rows = []
    for week in BDB_WEEKS:
        t = pq.read_table(DATA / f'bdb2025/tracking_week_{week}.parquet',
                          columns=['gameId', 'playId', 'frameId', 'time', 'event'],
                          filters=[('club', '=', 'football')]).to_pandas()
        t = t[t.event.notna()]
        t['time'] = pd.to_datetime(t.time, utc=True, format='ISO8601')
        snap = t[t.event.isin(BDB_SNAP_EVENTS)].groupby(['gameId', 'playId']).agg(
            snap_frame=('frameId', 'min'), snap_time=('time', 'min'))
        t = t.join(snap, on=['gameId', 'playId'])
        after = t[t.frameId > t.snap_frame]
        ordered = after.sort_values('frameId')
        key = ['gameId', 'playId']
        strict = ordered[ordered.event.isin(BDB_END_EVENTS)].groupby(key).agg(
            end_time=('time', 'last'), end_event=('event', 'last'))
        soft = ordered[ordered.event.isin(BDB_FALLBACK_END_EVENTS)].groupby(key).agg(
            end_time=('time', 'last'), end_event=('event', 'last'))
        end = strict.combine_first(soft)
        events = after.groupby(['gameId', 'playId']).event.agg(lambda e: set(e))
        frame = snap.join(end, how='left').join(events.rename('events'))
        frame['has_lateral'] = frame.events.map(lambda e: 'lateral' in e if isinstance(e, set) else False)
        frame['has_fumble'] = frame.events.map(lambda e: bool(e & {'fumble', 'qb_strip_sack'})
                                              if isinstance(e, set) else False)
        rows.append(frame.drop(columns='events').reset_index())
    b = pd.concat(rows, ignore_index=True)
    b['bdb_seconds'] = (b.end_time - b.snap_time).dt.total_seconds()
    b['old_game_id'] = b.gameId.astype(str)
    b['play_id'] = b.playId.astype(float)
    return b


# ---------------------------------------------------------------- analyses

STOP_ACTIONS = ['incomplete_pass', 'run_out_of_bounds', 'completion_out_of_bounds', 'pass_touchdown',
                'run_touchdown', 'interception', 'fumble_lost', 'field_goal', 'punt', 'spike']


def coverage(p: pd.DataFrame) -> None:
    snaps = p[p.clock_stop_reason.ne('not_a_snap')]
    status = pd.crosstab(snaps.live_label_status, snaps.season, margins=True)
    status = status.reindex([s for s, _ in STATUS_ORDER if s in status.index] + ['All'])
    table('status_by_season', 'Label status of snap rows by season', status,
          'First matching reason in `STATUS_ORDER`. 2021 has no `end_clock_time`.')
    scrim = snaps[~snaps.live_label_status.isin(['try', 'kickoff', 'not_a_snap']) & snaps.season.ge(2022)]
    share = pd.crosstab(scrim.action, scrim.live_label_status.eq('ok'), normalize='index').rename(
        columns={True: 'share_ok', False: 'share_excluded'})
    share['n'] = scrim.action.value_counts()
    missing = pd.crosstab(scrim.action, scrim.live_label_status.eq('missing_timestamp'), normalize='index')
    share['share_missing_ts'] = missing.get(True, 0.0)
    table('ok_share_by_action', 'Usable-label share by action (scrimmage snaps, 2022-2025)',
          share[share.index.notna()][['n', 'share_ok', 'share_missing_ts']].sort_values('n', ascending=False))
    restart = pd.crosstab(snaps.clock_stop_reason, snaps.clock_restart.fillna('unknown'))
    table('clock_restart', 'Clock state at dead ball (all seasons)', restart)


def resolution(p: pd.DataFrame) -> None:
    rows = {}
    s = p[p.clock_stop_reason.ne('not_a_snap') & p.season.ge(2022)]
    for season, g in s.groupby('season'):
        ms_start = (g.start.dt.microsecond // 1000).dropna()
        ms_end = (g.end.dt.microsecond // 1000).dropna()
        rows[season] = {'n_start': len(ms_start), 'frac_start_whole_s': (ms_start == 0).mean(),
                        'frac_end_whole_s': (ms_end == 0).mean(),
                        'frac_ms_last_digit_037': ms_end.mod(10).isin([0, 3, 7]).mean(),
                        'frac_start_ms_037': (ms_start.mod(10).isin([0, 3, 7])).mean(),
                        'frac_ok_rows_whole_s': ((g.start.dt.microsecond == 0) | (g.end.dt.microsecond == 0))[
                            g.live_label_status.eq('ok')].mean()}
    table('timestamp_resolution', 'Timestamp resolution (snap rows)', pd.DataFrame.from_dict(rows, orient='index'),
          'Milliseconds ending in 0/3/7 = a 1/30 s (video frame) grid. A true 1/30 s grid has 1/30 = 3.3% of '
          'stamps on whole seconds; the excess whole-second starts sit almost entirely on rows missing '
          'end_clock_time (and 2022 punts/field goals), so few `ok` rows are affected.')
    w = p[p.season.ge(2022) & p.clock_stop_reason.isin(['incomplete_pass']) & p.gc_next.notna() &
          p.next_clock.gt(0) & p.penalty.ne(1)].copy()
    w['start_whole'] = (w.start.dt.microsecond == 0)
    w['err'] = w.timestamp_seconds - w.gc_next
    table('whole_second_err', 'Incomplete passes: timestamp minus game clock by start-stamp resolution',
          grouped(w, 'start_whole', 'err'))


def clock_stopping(p: pd.DataFrame) -> pd.DataFrame:
    c = p[p.live_label_status.eq('ok') & p.action.isin(STOP_ACTIONS) & p.clock_restart.eq('snap') &
          p.gc_next.notna() & p.next_clock.gt(0) & p.gc_next.ge(0)].copy()
    # Punts and field goals stop the clock at the dead ball; the next snap restarts it.
    c['err'] = c.timestamp_seconds - c.gc_next
    c['venue'] = c.home_team
    table('stop_by_action', 'Clock-stopping plays: timestamp label minus game-clock difference (d), by action',
          grouped(c, 'action', 'err'),
          'Clean `ok` rows whose outcome stops the clock until the snap; next record in the same quarter with '
          'clock > 0. Positive = timestamp longer. d is a difference, not label error: the game clock '
          'includes operator lag and whole-second quantization of two readings.')
    table('stop_by_season', 'Clock-stopping plays by season', grouped(c, 'season', 'err'))
    table('stop_by_quarter', 'Clock-stopping plays by quarter', grouped(c, 'qtr', 'err'))
    oob = c[c.action.isin(['run_out_of_bounds', 'completion_out_of_bounds'])]
    table('stop_oob_quarter', 'Out-of-bounds plays inside the 2:00/5:00 windows, by quarter',
          grouped(oob, 'qtr', 'err'))
    venue = grouped(c, 'venue', 'err', min_n=100).sort_values('median')
    table('stop_by_venue', 'Clock-stopping plays by home team (stat crew / venue proxy), sorted by median',
          venue, 'Home team operates the clock and the stat crew. Teams with < 100 plays omitted.')
    ref = grouped(c, 'referee', 'err', min_n=100).sort_values('median')
    table('stop_by_referee', 'Clock-stopping plays by referee (officiating crew)', ref)
    per_game = c.groupby('game_id').err.agg(['median', 'count'])
    per_game = per_game[per_game['count'] >= 15]
    q = per_game['median'].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    spread = pd.DataFrame({'per_game_median_err': q})
    spread.loc['games'] = len(per_game)
    spread.loc['games |median| > 0.5 s'] = (per_game['median'].abs() > 0.5).sum()
    spread.loc['games |median| > 1 s'] = (per_game['median'].abs() > 1).sum()
    table('stop_per_game', 'Per-game median difference (games with >= 15 clock-stopping plays)', spread)
    # Rounding of the displayed clock: which integer conversion of the timestamp matches the game clock?
    x = c[c.action.eq('incomplete_pass')]
    r = pd.DataFrame({'floor': (np.floor(x.timestamp_seconds) == x.gc_next).mean(),
                      'round': (np.rint(x.timestamp_seconds) == x.gc_next).mean(),
                      'ceil': (np.ceil(x.timestamp_seconds) == x.gc_next).mean(),
                      'within_1s_any': ((x.timestamp_seconds - x.gc_next).abs() < 1).mean()}, index=['share'])
    table('rounding', 'Incomplete passes: which integer of the timestamp equals the game-clock difference', r,
          'Game clock is reported in whole seconds; a pure truncation of both readings gives a symmetric '
          'triangular error on (-1, 1) with MAE 1/3 s.')
    offsets = {f'{d:+.2f}': (np.rint(x.timestamp_seconds + d) == x.gc_next).mean()
               for d in [-0.25, 0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]}
    table('rounding_offset', 'Incomplete passes: share where game clock = round(timestamp + delta)',
          pd.DataFrame(offsets, index=['share_exact']),
          'Flat across +0.10..+0.25: the game-clock difference of two independently truncated readings '
          'does not identify a single offset. Only ~57% match exactly for any delta.')
    fractional = x.assign(frac_bin=np.floor((x.timestamp_seconds % 1) * 10) / 10)
    table('rounding_by_fraction', 'Incomplete passes: difference by fractional part of the timestamp label',
          grouped(fractional, 'frac_bin', 'err'))
    # Is a missing timestamp informative? Compare the game-clock label where both exist and where not.
    base = p[p.season.ge(2022) & p.action.isin(STOP_ACTIONS) & p.clock_restart.eq('snap') &
             p.live_label_status.isin(['ok', 'missing_timestamp']) & p.gc_next.notna() & p.next_clock.gt(0)]
    later = base[base.season.ge(2023)]  # 2022 is missing far more often; keep the comparison within 2023-2025.
    miss = later.assign(timestamp=np.where(later.live_label_status.eq('ok'), 'present', 'missing'))
    rows = {}
    for (a, t), g in miss.groupby(['action', 'timestamp']):
        rows[(a, t)] = {'n': len(g), 'gc_median': g.gc_next.median(), 'gc_mean': g.gc_next.mean(),
                        'gc_p90': g.gc_next.quantile(0.9)}
    table('missing_informative', 'Clock-stopping plays, 2023-2025: game-clock label by timestamp presence',
          pd.DataFrame.from_dict(rows, orient='index'),
          'If missing timestamps were random, game-clock durations would match across the two groups. '
          'Medians only; still confounded by venue.')
    scrim = p[p.season.ge(2022) & p.play_type.isin(['pass', 'run'])]
    venue = scrim.end.isna().groupby([scrim.season, scrim.home_team]).mean().rename('share_missing_end')
    worst = venue.groupby(level=0, group_keys=False).nlargest(3).to_frame()
    worst['season_share'] = [scrim[scrim.season.eq(s)].end.isna().mean() for s in worst.index.get_level_values(0)]
    table('missing_by_venue', 'Run/pass plays missing end_clock_time: three worst home teams per season', worst,
          'Missingness is clustered by venue (stat crew), not by week or whole games.')
    by_season = pd.crosstab(base.season, base.live_label_status, normalize='index')
    table('missing_by_season_stop', 'Clock-stopping plays: missing-timestamp share by season', by_season)
    return c


def clock_flag(p: pd.DataFrame) -> None:
    """Validate clock_restart: a stopped clock leaves next-row clock difference ~ live time."""
    nxt = p.next_play_type.isin(['pass', 'run', 'punt', 'field_goal', 'qb_kneel', 'qb_spike']) & ~p.next_timeout
    v = p[p.season.ge(2022) & p.timestamp_seconds.notna() & nxt & p.gc_next.notna() & p.next_clock.gt(0) &
          p.clock_restart.notna()].copy()
    v['excess'] = v.gc_next - v.timestamp_seconds
    rows = {}
    for (reason, q), g in v.groupby(['clock_stop_reason', 'qtr']):
        rows[(reason, int(q))] = {'n': len(g), 'restart': g.clock_restart.iloc[0],
                                  'median_excess': g.excess.median(), 'share_excess_gt_3s': (g.excess > 3).mean()}
    table('clock_flag', 'Clock-running flag vs observed runoff to the next snap (2022-2025)',
          pd.DataFrame.from_dict(rows, orient='index'),
          'excess = next-snap game-clock difference minus timestamp live time. A stopped clock ("snap") '
          'should give excess ~0; a running or ready-restarted clock gives the between-play runoff. Next '
          'record must be a scrimmage snap (no timeout row between), same quarter, clock > 0.')
    oob = v[v.clock_stop_reason.isin(['out_of_bounds_in_window', 'out_of_bounds_restart_on_ready'])]
    oob = oob.assign(dead_bin=pd.cut(oob.dead_clock, [-1, 120, 300, 420, 900]))
    rows = {(int(q), str(b)): {'n': len(g), 'median_excess': g.excess.median(),
                               'share_excess_gt_3s': (g.excess > 3).mean()}
            for (q, b), g in oob.groupby(['qtr', 'dead_bin'], observed=True)}
    table('oob_window', 'Out of bounds: runoff by quarter and dead-ball clock (s)',
          pd.DataFrame.from_dict(rows, orient='index'),
          'Checks the 2:00 (Q2) / 5:00 (Q4) window edges and the overtime assumption (Q5 treated like Q4).')


def tracking(p: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    m = b.merge(p[p.season.eq(2022)], on=['old_game_id', 'play_id'], how='inner', validate='one_to_one')
    m['snap_offset'] = (m.start - m.snap_time).dt.total_seconds()
    m['end_offset'] = (m.end - m.end_time).dt.total_seconds()
    m['err'] = m.timestamp_seconds - m.bdb_seconds
    cov = pd.DataFrame({'bdb_plays': [len(b)], 'matched_to_pbp': [len(m)],
                        'no_end_event': [int(b.end_time.isna().sum())],
                        'matched_ok_label': [int(m.live_label_status.eq('ok').sum())]})
    table('bdb_coverage', 'BDB 2025 (2022 weeks 1-9) coverage', cov.T.rename(columns={0: 'plays'}),
          f'Snap = first of {BDB_SNAP_EVENTS}. Dead ball = last of {BDB_END_EVENTS} after the snap, else '
          f'last of {BDB_FALLBACK_END_EVENTS}. 7 BDB plays carry only an auto-detected snap and are omitted. '
          'BDB `playNullifiedByPenalty` is N on every play; penalties are excluded via the pbp status. '
          f'Cells with n < {BDB_MIN_CELL} are suppressed in all BDB tables.')
    ok = m[m.live_label_status.eq('ok') & m.end_time.notna()].copy()
    ok['category'] = np.select(
        [ok.action.eq('sack'), ok.clock_restart.eq('running') & ok.action.eq('run_inbounds'),
         ok.clock_restart.eq('running') & ok.action.eq('completion_inbounds'),
         ok.clock_restart.eq('running'), ok.clock_restart.eq('ready'), ok.clock_restart.eq('snap')],
        ['sack', 'running_clock_run', 'running_clock_completion', 'running_clock_other',
         'out_of_bounds_restart_on_ready', 'clock_stopping'], default='other')
    table('bdb_snap_offset', 'time_of_day minus tracking snap frame (s)', grouped(ok, 'category', 'snap_offset', min_n=BDB_MIN_CELL))
    table('bdb_end_offset', 'end_clock_time minus tracking dead-ball event (s)',
          grouped(ok, 'category', 'end_offset', min_n=BDB_MIN_CELL))
    table('bdb_err_category', 'Timestamp label minus tracking snap-to-dead-ball, by category',
          grouped(ok, 'category', 'err', min_n=BDB_MIN_CELL), 'Tracking is 10 Hz (0.1 s); its "dead ball" is the event frame, '
          'not the whistle.')
    table('bdb_err_action', 'Timestamp label minus tracking duration, by action', grouped(ok, 'action', 'err', min_n=BDB_MIN_CELL))
    table('bdb_err_end_event', 'Timestamp label minus tracking duration, by tracking end event',
          grouped(ok, 'end_event', 'err', min_n=BDB_MIN_CELL))
    ok['complication'] = np.select([ok.has_lateral, ok.has_fumble, ok.return_yards.fillna(0).ge(20)],
                                   ['lateral', 'fumble', 'return_20_plus'], default='none')
    table('bdb_complications', 'Laterals, fumbles and long returns vs tracking', grouped(ok, 'complication', 'err', min_n=BDB_MIN_CELL))
    venue = grouped(ok, 'home_team', 'err', min_n=50)
    spread = pd.DataFrame({'venues': [len(venue)], 'min_median': [venue['median'].min()],
                           'max_median': [venue['median'].max()], 'max_mae': [venue['mae'].max()],
                           'min_within_0.5s': [venue['within_0.5s'].min()]})
    table('bdb_venue', 'Timestamp minus tracking: spread across home teams (venues with >= 50 plays)', spread)
    agree = pd.crosstab(ok.out_of_bounds.eq(1).map({True: 'pbp_out_of_bounds', False: 'pbp_inbounds'}),
                        ok.end_event.eq('out_of_bounds').map({True: 'tracking_ends_oob', False: 'tracking_other'}))
    table('bdb_oob_agreement', 'Out-of-bounds flag: pbp vs last tracking end event (BDB, ok plays)', agree,
          'Disagreements would flip clock_restart between running and ready/snap.')
    # Running-clock plays: compare the game-clock difference too (which includes runoff).
    running = ok[ok.category.isin(['running_clock_run', 'running_clock_completion'])]
    gc = running.assign(gc_minus_tracking=running.gc_next - running.bdb_seconds)
    table('bdb_running_gc', 'Running-clock plays: next-row game-clock difference minus tracking (runoff included)',
          grouped(gc, 'category', 'gc_minus_tracking', min_n=BDB_MIN_CELL))
    stops = ok[ok.category.eq('clock_stopping') & ok.gc_next.notna() & ok.next_clock.gt(0)]
    three = pd.DataFrame({'timestamp_minus_tracking': summary(stops.err),
                          'gameclock_minus_tracking': summary(stops.gc_next - stops.bdb_seconds),
                          'timestamp_minus_gameclock': summary(stops.timestamp_seconds - stops.gc_next)}).T
    table('bdb_three_way', 'Clock-stopping plays in BDB: three-way comparison', three)
    excluded = m[m.live_label_status.ne('ok') & m.timestamp_seconds.notna() & m.end_time.notna()]
    table('bdb_excluded_status', 'Excluded-status plays (with timestamps) vs tracking',
          grouped(excluded.assign(err=excluded.timestamp_seconds - excluded.bdb_seconds), 'live_label_status', 'err', min_n=BDB_MIN_CELL))
    return ok


def obvious_timeouts(p: pd.DataFrame, bdb: pd.DataFrame) -> None:
    trailing_or_tied = np.where(p.next_timeout_team.eq(p.posteam), p.score_differential <= 0,
                                np.where(p.next_timeout_team.eq(p.defteam), p.score_differential >= 0, False))
    late = ((p.qtr.eq(4) & p.dead_clock.le(300)) | (p.qtr.eq(2) & p.dead_clock.le(120)))
    t = p[p.live_label_status.eq('ok') & p.clock_restart.eq('running') &
          p.action.isin(['run_inbounds', 'completion_inbounds', 'sack']) & p.next_timeout &
          p.qtr.eq(p.next_qtr) & late & trailing_or_tied & p.gc_next.notna()].copy()
    t['caller'] = np.where(t.next_timeout_team.eq(t.posteam), 'offense', 'defense')
    t['reaction'] = t.gc_next - t.timestamp_seconds
    table('timeout_reaction', 'Obvious timeouts: game clock to the timeout minus timestamp live time (reaction)',
          grouped(t, 'caller', 'reaction'),
          'Running-clock inbounds run / completion / sack, `ok` label, trailing-or-tied team calls the next '
          'record\'s timeout, Q4 dead clock <= 5:00 or Q2 <= 2:00. The next record being a timeout does not '
          'make it immediate: the right tail is huddle/pre-snap timeouts, so read medians. A constant '
          'timestamp bias is indistinguishable from reaction time; the live-time-bin table is the test.')
    t['live_bin'] = pd.cut(t.timestamp_seconds, [0, 3, 4, 5, 6, 8, 30])
    table('timeout_reaction_live', 'Obvious-timeout reaction by timestamp live-time bin (flat = no scale error)',
          grouped(t, 'live_bin', 'reaction'))
    table('timeout_reaction_season', 'Obvious-timeout reaction by season', grouped(t, 'season', 'reaction'))
    table('timeout_reaction_quarter', 'Obvious-timeout reaction by quarter', grouped(t, 'qtr', 'reaction'))
    table('timeout_reaction_action', 'Obvious-timeout reaction by action', grouped(t, 'action', 'reaction'))
    # Same check for clock-stopping incomplete passes would be zero-runoff; use tracking overlap instead.
    o = t.merge(bdb[['old_game_id', 'play_id', 'bdb_seconds']], on=['old_game_id', 'play_id'])
    if len(o):
        both = pd.DataFrame({'gc_to_timeout_minus_tracking': summary(o.gc_next - o.bdb_seconds),
                             'timestamp_minus_tracking': summary(o.timestamp_seconds - o.bdb_seconds)}).T
        table('timeout_bdb_overlap', 'Obvious timeouts that are also in BDB tracking', both)


def edge_cases(p: pd.DataFrame, stops: pd.DataFrame) -> None:
    s = p[p.season.ge(2022) & p.clock_stop_reason.ne('not_a_snap')]
    expired = s[s.clock_stop_reason.eq('period_expired') & s.live_label_status.eq('ok')]
    e = pd.DataFrame({'plays': [len(expired)],
                      'median_live_minus_remaining': [(expired.timestamp_seconds -
                                                       expired.quarter_seconds_remaining).median()],
                      'share_next_clock_zero': [expired.next_clock.eq(0).mean()]})
    table('period_expired', 'Plays whose timestamp live time reaches 0:00', e,
          'The game-clock difference is censored at the time left; the timestamp observes the full live time.')
    oddities = s[s.season.ge(2022)]
    odd = pd.DataFrame({
        'nonpositive': oddities[oddities.live_label_status.eq('nonpositive_duration')].action.value_counts(),
        'implausible_gt_30s': oddities[oddities.live_label_status.eq('implausible_duration')].action.value_counts(),
    }).fillna(0).astype(int)
    table('odd_durations', 'Nonpositive and >30 s durations by action (2022-2025)', odd)
    cross = s[s.start.notna() & s.end.notna()]
    mid = pd.DataFrame({'plays_crossing_utc_midnight': [int((cross.start.dt.date != cross.end.dt.date).sum())],
                        'their_median_seconds': [cross[cross.start.dt.date != cross.end.dt.date]
                                                 .timestamp_seconds.median()],
                        'games_spanning_utc_midnight': [int(cross.groupby('game_id').start.agg(
                            lambda x: x.dt.date.nunique() > 1).sum())]})
    table('midnight', 'UTC midnight crossings', mid, 'Full ISO timestamps carry the date, so durations are unaffected.')
    special = s[s.timestamp_seconds.notna() & s.gc_next.notna() & s.next_clock.gt(0) & (
        (s.live_label_status.eq('penalty') & s.incomplete_pass.eq(1)) |
        (s.live_label_status.eq('replay_review') & s.clock_restart.eq('snap')))]
    special = special.assign(err=special.timestamp_seconds - special.gc_next)
    table('excluded_vs_gc', 'Penalties on incomplete passes, and reviewed clock-stopping plays, vs game clock',
          grouped(special, 'live_label_status', 'err'),
          'Penalty plays often stop the clock for enforcement and the next record may be the replayed down.')
    ks = s[s.action.isin(['kneel', 'spike']) & s.live_label_status.eq('ok')]
    table('kneel_spike', 'Kneels and spikes: live time', grouped(ks, 'action', 'timestamp_seconds'))
    spikes = stops[stops.action.eq('spike')]
    table('spike_vs_gc', 'Spikes vs game clock', grouped(spikes, 'action', 'err'))
    comp = stops.assign(complication=np.select(
        [stops.lateral_reception.eq(1) | stops.lateral_rush.eq(1) | stops.lateral_return.eq(1),
         stops.fumble.eq(1), stops.return_yards.fillna(0).ge(20)], ['lateral', 'fumble', 'return_20_plus'],
        default='none'))
    table('complications_vs_gc', 'Clock-stopping plays with laterals, fumbles or long returns vs game clock',
          grouped(comp, 'complication', 'err'))
    long = s[s.live_label_status.eq('ok') & s.action.isin(['run_inbounds', 'run_out_of_bounds',
                                                            'completion_inbounds', 'completion_out_of_bounds'])]
    long = long.assign(yards=pd.cut(long.yards_gained, [-100, 0, 10, 20, 40, 110]))
    table('live_by_yards', 'Runs and completions: live time by yards gained (ok labels), sanity check', grouped(long, 'yards',
                                                                                          'timestamp_seconds'))
    kick = p[p.season.ge(2022) & p.play_type.eq('kickoff') & p.timestamp_seconds.notna() & p.penalty.ne(1) &
             p.gc_next.notna() & p.next_clock.gt(0)]
    kick = kick.assign(err=kick.timestamp_seconds - kick.gc_next,
                       touchback=np.where(kick.desc.str.contains('Touchback', case=False), 'touchback', 'returned'))
    table('kickoff_vs_gc', 'Kickoffs: timestamp minus game clock (clock starts on the touch)',
          grouped(kick, 'touchback', 'err'))
    tb = p[p.season.ge(2022) & p.timeout_before]
    seen = pd.DataFrame({'timeout_before_snaps': [int(tb.play_type.isin(['pass', 'run', 'punt', 'field_goal',
                                                                          'qb_kneel', 'qb_spike', 'kickoff',
                                                                          'extra_point']).sum())],
                         'timeout_before_no_play': [int(tb.play_type.eq('no_play').sum())],
                         'charged_timeout_records': [int((p.season.ge(2022) & p.timeout.eq(1)).sum())],
                         'charged_on_play_rows': [int((p.season.ge(2022) & p.timeout_after_play).sum())]})
    table('timeout_before', '`timeout_before` coverage (2022-2025)', seen.T.rename(columns={0: 'count'}))


def analyse() -> str:
    p = load_pbp()
    bdb = load_bdb()
    coverage(p)
    resolution(p)
    stops = clock_stopping(p)
    clock_flag(p)
    tracking(p, bdb)
    obvious_timeouts(p, bdb)
    edge_cases(p, stops)
    return '\n'.join(f'### {title}\n\n{note + chr(10) + chr(10) if note else ""}{body}\n'
                     for title, note, body in TABLES)


def main() -> None:
    if '--dry-run' in sys.argv:  # Iterate on tables without recording a run.
        (DATA / 'live-play-timing').mkdir(parents=True, exist_ok=True)
        (DATA / 'live-play-timing/tables.md').write_text(analyse())
        return
    files = [DATA / f'raw/play_by_play_{s}.parquet' for s in SEASONS]
    files += [DATA / 'external/nflverse_games.csv', DATA / 'bdb2025/plays.csv']
    files += [DATA / f'bdb2025/tracking_week_{w}.parquet' for w in BDB_WEEKS]
    sources = [json.loads((DATA / f'raw/play_by_play_{s}.source.json').read_text()) for s in SEASONS]
    sources += [{'url': 'https://github.com/nflverse/nfldata/blob/master/data/games.csv',
                 'attribution': 'nflverse nfldata games (referee)', 'license': 'see nflverse terms',
                 'retrieved_at': 'copied from a sibling worktree; download time unknown'},
                {'url': 'https://www.kaggle.com/competitions/nfl-big-data-bowl-2025/data',
                 'attribution': 'NFL Big Data Bowl 2025', 'license': 'Kaggle competition terms (no redistribution)',
                 'retrieved_at': 'copied from a sibling worktree; download time unknown'}]
    dataset = register_dataset(ROOT, files, sources=sources,
                               recipe={'version': 1, 'label': 'live_time.live_time_labels',
                                       'bdb_end_events': BDB_END_EVENTS, 'bdb_snap_events': BDB_SNAP_EVENTS,
                                       'bdb_fallback_end_events': BDB_FALLBACK_END_EVENTS},
                               destination=DATA / 'live-play-timing/manifest.json')
    config = {'label_definition': LABEL_DEFINITION, 'status_order': STATUS_ORDER}
    with Run(ROOT, name='live-play-timing-validation', dataset=dataset, config=config,
             splits={'evaluation': 'all of 2022-2025; BDB = 2022 weeks 1-9'},
             features=['time_of_day', 'end_clock_time', 'quarter_seconds_remaining']) as run:
        text = analyse()
        header = f'<!-- generated by validate.py; run {run.manifest["run_id"]} -->\n\n'
        (run.path / 'tables.md').write_text(header + text)
        run.artifact(run.path / 'tables.md')
        run.log_metrics(METRICS)
        print(run.manifest['run_id'])


if __name__ == '__main__':
    main()
