"""Versioned nflverse preparation. No tactical state enters FEATURES."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .chronology import POLICY, order_plays
from .tracking import digest, register_dataset, write_json

VERSION = 2
NUMERIC = ['yardline_100', 'shotgun', 'defenders_in_box', 'temp', 'wind', 'kickoff_touchback_spot']
CATEGORICAL = ['action', 'posteam', 'defteam', 'roof', 'surface', 'offense_formation',
               'offense_personnel', 'defense_personnel']
FEATURES = NUMERIC + CATEGORICAL
MINIMAL = ['yardline_100', 'action', 'kickoff_touchback_spot']
BINS = np.array([-101, -15, -7, -3, -1, 0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 45, 101])
EVENTS = ['advance', 'incomplete', 'sack', 'scramble', 'interception', 'fumble_lost',
          'offense_touchdown', 'defense_touchdown', 'safety', 'penalty', 'punt', 'punt_blocked',
          'kickoff', 'touchback', 'kick_recovered', 'field_goal_made', 'field_goal_missed',
          'field_goal_blocked', 'extra_point_made', 'extra_point_missed', 'try_success',
          'try_failure', 'defensive_try_score']
ACTIONS = ['run', 'dropback', 'punt', 'field_goal', 'kickoff', 'extra_point',
           'two_point_run', 'two_point_pass', 'kneel', 'spike']
ALLOWED = {
    'run': ['advance', 'fumble_lost', 'offense_touchdown', 'defense_touchdown', 'safety', 'penalty'],
    'dropback': ['advance', 'incomplete', 'sack', 'scramble', 'interception', 'fumble_lost',
                 'offense_touchdown', 'defense_touchdown', 'safety', 'penalty'],
    'punt': ['kick_recovered', 'punt', 'punt_blocked', 'touchback', 'fumble_lost', 'offense_touchdown',
             'defense_touchdown', 'safety', 'penalty'],
    'kickoff': ['kickoff', 'touchback', 'kick_recovered', 'offense_touchdown',
                'defense_touchdown', 'penalty', 'safety'],
    'field_goal': ['fumble_lost', 'field_goal_made', 'field_goal_missed', 'field_goal_blocked',
                   'offense_touchdown', 'defense_touchdown', 'penalty'],
    'extra_point': ['extra_point_made', 'extra_point_missed', 'defensive_try_score', 'penalty'],
    'two_point_run': ['try_success', 'try_failure', 'defensive_try_score', 'penalty'],
    'two_point_pass': ['try_success', 'try_failure', 'defensive_try_score', 'penalty'],
    'kneel': ['advance', 'fumble_lost', 'safety', 'penalty'],
    'spike': ['incomplete', 'fumble_lost', 'penalty'],
}
FIXED_ZERO = {'incomplete', 'penalty', 'offense_touchdown', 'defense_touchdown', 'safety',
              'touchback', 'field_goal_made', 'field_goal_missed', 'field_goal_blocked',
              'extra_point_made', 'extra_point_missed', 'try_success', 'try_failure', 'defensive_try_score'}
MARKS = ['yards_gained', 'return_yards', 'kick_distance', 'penalty_yards', 'penalty_type',
         'penalty_side', 'no_play', 'out_of_bounds', 'live_seconds', 'ball_displacement',
         'displacement_observed', 'touchback', 'fumble_lost', 'interception', 'complete_pass',
         'base_event', 'actor_points', 'opponent_points', 'observed_next_actor_coordinate',
         'observed_next_possession', 'receiving_touchback_spot', 'double_turnover', 'raw_touchdown']


def download(root: Path, seasons: list[int]) -> list[dict]:
    sources = []
    for season in seasons:
        for release, name in [('pbp', f'play_by_play_{season}.parquet'),
                              ('pbp_participation', f'pbp_participation_{season}.parquet')]:
            path = root / 'data/raw' / name
            sidecar = path.with_suffix('.source.json')
            url = f'https://github.com/nflverse/nflverse-data/releases/download/{release}/{name}'
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix('.part')
                with urlopen(url, timeout=120) as response, temporary.open('wb') as stream:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
                temporary.replace(path)
                info = {'url': url, 'retrieved_at': datetime.now(UTC).isoformat(),
                        'retrieval_time_kind': 'download_observed'}
            elif sidecar.exists():
                info = json.loads(sidecar.read_text())
                if info['sha256'] != digest(path):
                    raise ValueError(f'Raw file changed since registration: {path}')
            else:
                info = {'url': url, 'registered_at': datetime.now(UTC).isoformat(),
                        'retrieval_time_kind': 'preexisting_file_actual_download_time_unknown'}
            info.update({'path': str(path.relative_to(root)), 'sha256': digest(path),
                         'attribution': 'nflverse; participation includes NFL NGS / FTN charting',
                         'license': 'See https://nflverse.nflverse.com/#data and upstream source terms; '
                                    'do not assume participation has the same terms as play-by-play'})
            write_json(sidecar, info)
            sources.append(info)
    return sources


def prepare_season(p: pd.DataFrame, participation: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    p, chronology = order_plays(p)
    participation = participation.rename(columns={'nflverse_game_id': 'game_id'})
    if participation.duplicated(['game_id', 'play_id']).any():
        raise ValueError('Duplicate participation keys')
    cols = ['game_id', 'play_id', 'offense_formation', 'offense_personnel',
            'defense_personnel', 'defenders_in_box']
    p = p.merge(participation[cols], on=['game_id', 'play_id'], how='left', validate='one_to_one',
                indicator=True, sort=False)
    audit = {'raw_rows': len(p), 'participation_matches': int(p['_merge'].eq('both').sum()),
             'chronology': chronology}
    p['action'] = p.play_type.map({'run': 'run', 'pass': 'dropback', 'punt': 'punt',
                                 'kickoff': 'kickoff', 'field_goal': 'field_goal',
                                 'extra_point': 'extra_point', 'qb_kneel': 'kneel', 'qb_spike': 'spike'})
    p.loc[p.qb_dropback.eq(1) & ~p.qb_spike.eq(1), 'action'] = 'dropback'
    p.loc[p.two_point_attempt.eq(1), 'action'] = np.where(
        p.loc[p.two_point_attempt.eq(1), 'rush_attempt'].eq(1), 'two_point_run', 'two_point_pass')
    # Identify called families for erased live plays; never assign timeout rows to an action.
    nullified = p.play_type.eq('no_play') & p.desc.str.contains('penalt', case=False, na=False)
    inferred_pass = nullified & p.desc.str.contains(r'\bpass\b|sacked|scrambles', case=False, na=False)
    inferred_run = nullified & p.desc.str.contains(
        r'\b(?:left|right) (?:end|guard|tackle)\b|up the middle', case=False, na=False)
    p.loc[inferred_pass, 'action'] = 'dropback'
    p.loc[inferred_run & ~inferred_pass, 'action'] = 'run'
    audit['unassigned_penalty_rows'] = int((nullified & p.action.isna()).sum())
    audit['nullified_action_inferred'] = int((inferred_pass | inferred_run).sum())
    audit['administrative_or_unknown_action_rows'] = int(p.action.isna().sum())
    p['no_play'] = p.play_type.eq('no_play').astype(int)
    # Actor is the kicking team on kickoffs (nflverse posteam is the receiving team).
    kickoff = p.action.eq('kickoff')
    old_offense = p.posteam.copy()
    p.loc[kickoff, 'posteam'] = p.loc[kickoff, 'defteam']
    p.loc[kickoff, 'defteam'] = old_offense[kickoff]
    p.loc[kickoff, 'yardline_100'] = 100 - p.loc[kickoff, 'yardline_100']
    p['kickoff_touchback_spot'] = np.select([p.season.ge(2025), p.season.ge(2024)], [35, 30], default=25)
    p['event'] = 'advance'
    assignments = [
        (p.action.eq('dropback') & p.incomplete_pass.eq(1), 'incomplete'),
        (p.action.eq('spike'), 'incomplete'), (p.sack.eq(1), 'sack'),
        (p.qb_scramble.eq(1), 'scramble'), (p.action.eq('punt'), 'punt'),
        (p.action.eq('kickoff'), 'kickoff'),
        (p.action.eq('field_goal') & p.field_goal_result.eq('made'), 'field_goal_made'),
        (p.action.eq('field_goal') & ~p.field_goal_result.eq('made'), 'field_goal_missed'),
        (p.field_goal_result.eq('blocked'), 'field_goal_blocked'),
        (p.action.eq('extra_point') & p.extra_point_result.eq('good'), 'extra_point_made'),
        (p.action.eq('extra_point') & ~p.extra_point_result.eq('good'), 'extra_point_missed'),
        (p.punt_blocked.eq(1), 'punt_blocked'),
        (p.touchback.eq(1) & p.action.isin(['punt', 'kickoff']), 'touchback'),
        (p.own_kickoff_recovery.eq(1) & kickoff, 'kick_recovered'),
        (p.interception.eq(1), 'interception'), (p.fumble_lost.eq(1), 'fumble_lost'),
        (p.safety.eq(1), 'safety'),
        (p.touchdown.eq(1) & p.td_team.eq(p.posteam), 'offense_touchdown'),
        (p.touchdown.eq(1) & ~p.td_team.eq(p.posteam), 'defense_touchdown'),
        (p.two_point_attempt.eq(1) & p.two_point_conv_result.eq('success'), 'try_success'),
        (p.two_point_attempt.eq(1) & ~p.two_point_conv_result.eq('success'), 'try_failure'),
        ((p.defensive_two_point_conv.eq(1) | p.defensive_extra_point_conv.eq(1)), 'defensive_try_score'),
    ]
    for mask, event in assignments:
        p.loc[mask, 'event'] = event
    receiver_fumble = (p.fumble_lost.eq(1) & p.action.isin(['punt', 'kickoff'])
                       & ~p.fumbled_1_team.eq(p.posteam))
    p.loc[receiver_fumble & p.event.eq('fumble_lost'), 'event'] = 'kick_recovered'
    p['base_event'] = p.event
    p['actor_points'] = np.select([p.event.eq('offense_touchdown'), p.event.eq('field_goal_made'),
                                   p.event.eq('extra_point_made'), p.event.eq('try_success')], [6, 3, 1, 2], default=0)
    p['opponent_points'] = np.select([p.event.eq('defense_touchdown'), p.event.eq('safety'),
                                      p.event.eq('defensive_try_score')], [6, 2, 2], default=0)
    p.loc[p.penalty.eq(1) | nullified, 'event'] = 'penalty'
    p['penalty_side'] = np.select([p.penalty_team.eq(p.posteam), p.penalty_team.eq(p.defteam)],
                                  ['actor', 'opponent'], default='unknown')
    start = pd.to_datetime(p.time_of_day, errors='coerce', utc=True)
    end = pd.to_datetime(p.end_clock_time, errors='coerce', utc=True)
    duration = (end - start).dt.total_seconds()
    p['live_seconds'] = duration.where(duration.between(.25, 40))
    p['ball_displacement'] = p.yards_gained
    # Official next eligible spot is a target only, never a predictor. Never cross games,
    # halves, scoring/reset rows, or kickoffs. Fourth-down possession flips do not label turnovers.
    valid_spot = p.yardline_100.notna() & p.posteam.notna()
    spot = p[['yardline_100', 'posteam', 'action', 'game_half']].copy()
    spot['action'] = spot.action.fillna('unassigned')
    spot = spot.where(valid_spot)
    nxt = spot.groupby([p.game_id, p.game_half], sort=False, dropna=False).transform(
        lambda x: x.shift(-1).bfill())
    # groupby transform above only moves within games, including missing administrative rows.
    next_coordinate = np.where(nxt.posteam.eq(p.posteam), nxt.yardline_100, 100 - nxt.yardline_100)
    delta = p.yardline_100 - next_coordinate
    observed = (nxt.game_half.eq(p.game_half) & nxt.action.notna()
                & ~nxt.action.isin(['kickoff', 'extra_point', 'two_point_run', 'two_point_pass'])
                & ~p.touchdown.eq(1) & ~p.safety.eq(1))
    turnovers = p.base_event.isin(['interception', 'fumble_lost', 'punt_blocked'])
    p.loc[turnovers | p.action.isin(['punt', 'kickoff']), 'ball_displacement'] = np.nan
    p.loc[observed & (turnovers | p.action.isin(['punt', 'kickoff'])), 'ball_displacement'] = delta
    p['observed_next_actor_coordinate'] = pd.Series(next_coordinate, index=p.index).where(observed)
    p['observed_next_possession'] = np.where(observed, np.where(nxt.posteam.eq(p.posteam), 'actor', 'opponent'), 'unknown')
    p['receiving_touchback_spot'] = pd.Series(next_coordinate, index=p.index).where(
        observed & p.touchback.eq(1) & p.action.isin(['punt', 'kickoff']))
    p['double_turnover'] = p.interception.eq(1) & p.fumble_lost.eq(1)
    p['raw_touchdown'] = p.touchdown
    missed = observed & p.base_event.eq('field_goal_missed')
    p.loc[missed, 'ball_displacement'] = delta[missed]
    p['displacement_observed'] = observed & (turnovers | p.action.isin(['punt', 'kickoff']))
    # Kick distance is only a fallback target, never a feature. Missing turnover locations
    # stay missing rather than becoming invented next states.
    kicks = p.action.isin(['punt', 'kickoff']) & p.ball_displacement.isna()
    p.loc[kicks, 'ball_displacement'] = p.loc[kicks, 'kick_distance'] - p.loc[kicks, 'return_yards']
    p['model_yards'] = p.ball_displacement.fillna(0)
    p.loc[p.event.isin(FIXED_ZERO), 'model_yards'] = 0
    p['yard_bin'] = np.searchsorted(BINS[1:-1], p.model_yards.clip(-100, 100), side='right')
    valid = p.action.notna() & p.yardline_100.between(1, 99) & p.posteam.notna() & p.defteam.notna()
    valid &= ~p.play_deleted.fillna(0).eq(1)
    audit['invalid_position_or_teams_or_deleted'] = int((p.action.notna() & ~valid).sum())
    p = p.loc[valid].copy()
    # The physical field location exists at midfield; bound here to standard scrimmage space.
    bad = [(a, e) for a, e in zip(p.action, p.event, strict=True) if e not in ALLOWED[a]]
    if bad:
        raise ValueError(f'Unsupported action/event pairs: {set(bad)}')
    for c in CATEGORICAL:
        p[c] = p[c].fillna('unknown').astype(str)
    for c in NUMERIC:
        p[c] = pd.to_numeric(p[c], errors='coerce').fillna(-999).astype(float)
    p['defenders_in_box'] = p.defenders_in_box.where(p.defenders_in_box.between(1, 11), -999)
    audit.update({'retained_rows': len(p), 'live_seconds_coverage': float(p.live_seconds.notna().mean()),
                  'by_action': p.action.value_counts().to_dict(),
                  'by_event': p.event.value_counts().to_dict(),
                  'feature_missing_rates': {c: float(p[c].isin(['unknown', -999]).mean()) for c in FEATURES},
                  'missing_turnover_locations': int((p.event.isin(['interception', 'fumble_lost'])
                                                     & p.ball_displacement.isna()).sum())})
    return p[['game_id', 'play_id', 'season'] + FEATURES + ['event', 'yard_bin', 'model_yards'] + MARKS], audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seasons', type=int, nargs='+', default=list(range(2021, 2026)))
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output-dir', type=Path, default=Path('data/processed/chronology-v3'))
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / args.output_dir
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        raise FileExistsError('Refusing to overwrite a registered dataset; choose a new --output-dir')
    sources = download(root, args.seasons)
    frames, audits = [], {}
    for season in args.seasons:
        frame, audit = prepare_season(pd.read_parquet(root / f'data/raw/play_by_play_{season}.parquet'),
                                     pd.read_parquet(root / f'data/raw/pbp_participation_{season}.parquet'))
        frames.append(frame)
        audits[str(season)] = audit
        print(season, audit['retained_rows'], flush=True)
    destination = output / 'plays.parquet'
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(destination, index=False)
    write_json(output / 'audit.json', audits)
    register_dataset(root, [root / s['path'] for s in sources] + [destination], sources=sources,
                     recipe={'version': VERSION, 'seasons': args.seasons,
                             'transform_sha256': digest(Path(__file__)), 'features': FEATURES,
                             'chronology_policy': POLICY,
                             'chronology_sha256': digest(Path(__file__).with_name('chronology.py')),
                             'timing_sha256': digest(Path(__file__).with_name('timing.py')),
                             'yard_bins': BINS.tolist(), 'events': EVENTS},
                     destination=manifest_path)


if __name__ == '__main__':
    main()
