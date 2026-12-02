"""Separately registered pre-2025 exact-yard cohort and complete exclusion ledger."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import BINS, FIXED_ZERO
from .exact_yards import CLEAN_EVENTS
from .tracking import digest, register_dataset, write_json

DATA = Path('data/processed/exact-yards-v5')
REPORT = Path('reports/exact-yards-v5')
DEFINITION = {
    'population': 'Prepared corrected-chronology2021..2024 run/dropback records; no2025 observations.',
    'clean': 'Existing timing-v4 clean_mechanism: no penalty/offsetting text/flag, review/replay/challenge, '
             'deleted/aborted or no_play record. No duration qualification is applied.',
    'target': 'Actor-coordinate integer physical ball displacement. Incomplete0; offense touchdown at '
              'yardline100; defense touchdown/safety at yardline100-100. Other mechanisms use observed '
              'prepared displacement (ordinary yards_gained; turnovers require corrected next endpoint).',
    'eligibility': 'Clean run/dropback event with finite integer field position1..99, finite integer target, '
                   'nonfixed target strictly inside goal lines and consistent with recorded yard_bin.',
    'support': 'Nonfixed action/event needs>=20 eligible training labels; rule endpoints always supported. '
               'No label is removed for low/zero forecast probability. No per-yard/bin frequency threshold.',
    'selection_boundary': 'Conditional clean, observed target cohort; missingness/selection may be informative. '
                          'Does not identify full intended-action or penalty laws.',
    'forecast': 'Fixed corrected-v3 action-unshrunk mixture per chronological fold. Renormalize event/bin '
                'probabilities over clean mechanisms only; record removed penalty mass. All completions use '
                'the identical resulting joint cells. Full donor pools contain training seasons only, '
                'including original timing-preference filters, independently of clean training-label counts.',
}


def label(frame, quality):
    p = frame.merge(quality[['game_id', 'play_id', 'clean_mechanism']], on=['game_id', 'play_id'],
                    how='left', validate='one_to_one', sort=False)
    p['exact_yards'] = p.ball_displacement
    p.loc[p.event.eq('incomplete'), 'exact_yards'] = 0
    p.loc[p.event.eq('offense_touchdown'), 'exact_yards'] = p.yardline_100
    p.loc[p.event.isin(['defense_touchdown', 'safety']), 'exact_yards'] = p.yardline_100 - 100
    integer_y = np.isfinite(p.yardline_100) & (p.yardline_100 == np.rint(p.yardline_100))
    finite = np.isfinite(p.exact_yards)
    integer = finite & (p.exact_yards == np.rint(p.exact_yards))
    variable = ~p.event.isin(FIXED_ZERO)
    interior = (p.exact_yards > p.yardline_100 - 100) & (p.exact_yards < p.yardline_100)
    target_bin = np.searchsorted(BINS[1:-1], p.exact_yards.fillna(0), side='right')
    reason = np.select([
        ~p.action.isin(['run', 'dropback']), p.clean_mechanism.isna(), ~p.clean_mechanism.fillna(False),
        ~p.event.isin(CLEAN_EVENTS), ~integer_y | ~p.yardline_100.between(1, 99), ~finite, ~integer,
        variable & ~interior, variable & (target_bin != p.yard_bin)],
        ['outside_actions', 'missing_quality', 'unclean_record', 'unsupported_mechanism', 'noninteger_field',
         'missing_displacement', 'noninteger_target', 'inconsistent_geometry', 'inconsistent_yard_bin'],
        default='eligible')
    p['target_status'] = reason
    p['eligible'] = p.target_status.eq('eligible')
    p['endpoint_transformed'] = p.eligible & ~np.isclose(p.exact_yards, p.ball_displacement, equal_nan=True)
    return p


def main():
    root = Path.cwd()
    if (root / DATA / 'manifest.json').exists():
        raise FileExistsError('Exact-yard dataset already registered')
    parent_path = root / 'data/processed/chronology-v3/plays.parquet'
    quality_path = root / 'data/processed/timing-v4/evidence.parquet'
    parent = json.loads(parent_path.with_name('manifest.json').read_text())
    timing = json.loads(quality_path.with_name('manifest.json').read_text())
    frame = pd.read_parquet(parent_path, filters=[('season', '<=', 2024)])
    quality = pd.read_parquet(quality_path)
    p = label(frame, quality)
    if p.season.max() >= 2025 or p.duplicated(['game_id', 'play_id']).any():
        raise ValueError('Invalid exact-yard cohort')
    folder = root / DATA
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'cohort.parquet'
    p.to_parquet(path, index=False)
    raw = [root / f'data/raw/play_by_play_{year}.parquet' for year in range(2021, 2025)]
    manifest = register_dataset(root, [parent_path, quality_path, path, *raw], sources=parent['sources'],
                                recipe={'version': 5, 'definition': DEFINITION,
                                        'parent_dataset_id': parent['dataset_id'],
                                        'quality_dataset_id': timing['dataset_id'],
                                        'preparation_sha256': digest(Path(__file__)),
                                        'parent_2025_bytes': 'Parent file hashes contain2025 provenance; '
                                                             'parquet read filters exclude all2025 rows.'},
                                destination=folder / 'manifest.json')
    coverage = {}
    for year, g in p.groupby('season'):
        coverage[str(year)] = {'prepared_records': len(g), 'statuses': g.target_status.value_counts().to_dict(),
                               'by_action_event': {
                                   f'{a}|{e}': {'records': len(h), 'statuses': h.target_status.value_counts().to_dict(),
                                               'endpoint_transformations': int(h.endpoint_transformed.sum())}
                                   for (a, e), h in g.groupby(['action', 'event'], observed=True)}}
    write_json(root / REPORT / 'coverage.json', coverage)
    write_json(root / REPORT / 'dataset-manifest.json', manifest)
    print(manifest['dataset_id'], 'eligible', int(p.eligible.sum()), flush=True)


if __name__ == '__main__':
    main()
