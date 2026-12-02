"""Compare old preparation/clock labels to chronology-corrected targets by exact keys."""
from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path

import numpy as np
import pandas as pd

from .data import prepare_season
from .timing import clock_marks
from .tracking import Run, digest, write_json

LEGACY_COMMIT = '25c820cfc4e885fa9d153dd9e3952197802d9a37'
NEW_DIRECTORY = Path('data/processed/chronology-v3')
REPORT = Path('reports/chronology-v3')


def legacy_module(filename: str):
    source = subprocess.check_output(['git', 'show', f'{LEGACY_COMMIT}:src/football_transition/{filename}'])
    module = types.ModuleType(f'football_transition._legacy_{filename.removesuffix(".py")}')
    module.__package__ = 'football_transition.predictive'
    module.__file__ = f'{LEGACY_COMMIT}/{filename}'
    # Execute only this repository's fixed, reviewed historical Git object for reproducible comparison.
    exec(compile(source, module.__file__, 'exec'), module.__dict__)  # noqa: S102
    return module


def different(a: pd.Series, b: pd.Series) -> np.ndarray:
    return ~(a.eq(b) | (a.isna() & b.isna())).to_numpy()


def main():
    root = Path.cwd()
    directory = root / REPORT
    old_manifest = json.loads((root / 'data/processed/manifest.json').read_text())
    new_manifest = json.loads((root / NEW_DIRECTORY / 'manifest.json').read_text())
    legacy, old_clock = legacy_module('data.py'), legacy_module('timing.py')
    old_frame = pd.read_parquet(root / 'data/processed/plays.parquet')
    new_frame = pd.read_parquet(root / NEW_DIRECTORY / 'plays.parquet')
    report = {'old_dataset_id': old_manifest['dataset_id'], 'new_dataset_id': new_manifest['dataset_id'],
              'legacy_commit': LEGACY_COMMIT, 'note': '2025 is included for data-correction auditing only; '
                                                  'no 2025 model assessment, calibration or selection.',
              'by_season': {}, 'examples': [], 'all_action_coverage_preserved': True,
              'raw_sources_unchanged': old_manifest['sources'] == new_manifest['sources'],
              'dataset_path': str(NEW_DIRECTORY / 'plays.parquet'), 'changed_rows_csv': 'changed_rows.csv'}
    changes = []
    cfg = {'legacy_commit': LEGACY_COMMIT, 'preparation_version': new_manifest['recipe']['version'],
           'old_dataset_id': old_manifest['dataset_id'], 'seed': None,
           'audit_source_sha256': digest(Path(__file__))}
    with Run(root, name='chronology_v3_data_correction_audit', dataset=new_manifest, config=cfg,
             splits={'audit_only': list(range(2021, 2026)), 'model_development': 'pre2025_only'},
             features=new_manifest['recipe']['features']) as run:
        for year in range(2021, 2026):
            raw = pd.read_parquet(root / f'data/raw/play_by_play_{year}.parquet')
            part = pd.read_parquet(root / f'data/raw/pbp_participation_{year}.parquet')
            old, _ = legacy.prepare_season(raw, part)
            new, audit = prepare_season(raw, part)
            key = ['game_id', 'play_id']
            a = old.set_index(key).sort_index()
            b = new.set_index(key).sort_index()
            preserved = old_frame[old_frame.season.eq(year)].set_index(key).sort_index()
            pd.testing.assert_frame_equal(a, preserved, check_dtype=False)
            pd.testing.assert_frame_equal(b, new_frame[new_frame.season.eq(year)].set_index(key).sort_index(), check_dtype=False)
            assert a.index.equals(b.index), 'Correction unexpectedly changes retained key set'
            columns = ['yard_bin', 'model_yards', 'ball_displacement', 'observed_next_actor_coordinate',
                       'observed_next_possession', 'receiving_touchback_spot', 'displacement_observed',
                       'action', 'event']
            masks = {c: different(a[c], b[c]) for c in columns}
            any_change = np.logical_or.reduce(list(masks.values()))
            old_times = old_clock.clock_marks(raw).set_index(key).sort_index()
            new_times = clock_marks(raw).set_index(key).sort_index()
            clock_changed = different(old_times.measured_game_clock_seconds, new_times.measured_game_clock_seconds)
            retained_clock_changed = pd.Series(clock_changed, index=old_times.index).reindex(a.index).fillna(False).to_numpy()
            any_change |= retained_clock_changed
            by_action = {}
            for action in sorted(a.action.unique()):
                rows = a.action.eq(action).to_numpy()
                by_action[action] = {'rows_before': int(rows.sum()), 'rows_after': int(b.action.eq(action).sum()),
                                     'any_corrected_target_or_mark': int((any_change & rows).sum()),
                                     'yard_bins': int((masks['yard_bin'] & rows).sum()),
                                     'observed_next_coordinate': int((masks['observed_next_actor_coordinate'] & rows).sum()),
                                     'ball_displacement': int((masks['ball_displacement'] & rows).sum()),
                                     'game_clock_seconds': int((retained_clock_changed & rows).sum())}
            features_changed = {c: int(different(a[c], b[c]).sum()) for c in new_manifest['recipe']['features']}
            report['by_season'][str(year)] = {
                'raw_rows': len(raw), 'retained_rows_before': len(a), 'retained_rows_after': len(b),
                'changed_columns': {c: int(m.sum()) for c, m in masks.items()},
                'feature_changes': features_changed, 'changed_game_clock_rows_raw': int(clock_changed.sum()),
                'changed_game_clock_rows_retained': int(retained_clock_changed.sum()),
                'any_corrected_target_or_mark': int(any_change.sum()), 'by_action': by_action,
                'chronology': audit['chronology'], 'deleted_raw_rows': int(raw.play_deleted.eq(1).sum()),
                'raw_rows_with_missing_half': int(raw.game_half.isna().sum()),
                'raw_spot_rows_with_missing_half': int((raw.yardline_100.notna() & raw.posteam.notna() & raw.game_half.isna()).sum())}
            for idx in np.flatnonzero(any_change):
                game, play = a.index[idx]
                item = {'season': year, 'game_id': game, 'play_id': float(play), 'action': a.action.iloc[idx]}
                for c in columns:
                    for prefix, table in [('old', a), ('corrected', b)]:
                        item[f'{prefix}_{c}'] = table[c].iloc[idx]
                item['old_game_clock_seconds'] = old_times.measured_game_clock_seconds.reindex(a.index).iloc[idx]
                item['corrected_game_clock_seconds'] = new_times.measured_game_clock_seconds.reindex(a.index).iloc[idx]
                changes.append(item)
            report['all_action_coverage_preserved'] &= all(x['rows_before'] == x['rows_after'] for x in by_action.values())
            assert not any(features_changed.values()) and not masks['action'].any() and not masks['event'].any()
            print('Chronology audit', year, report['by_season'][str(year)]['changed_columns'], flush=True)
        changed = pd.DataFrame(changes)
        for game, play in [('2022_01_IND_HOU', 4120), ('2023_03_IND_BAL', 3909), ('2024_18_CHI_GB', 4036)]:
            item = changed[changed.game_id.eq(game) & changed.play_id.eq(play)].iloc[0]
            report['examples'].append({'game_id': game, 'play_id': play,
                                       'old_ball_displacement': float(item.old_ball_displacement),
                                       'corrected_ball_displacement': float(item.corrected_ball_displacement)})
        directory.mkdir(parents=True, exist_ok=True)
        changed.to_csv(directory / 'changed_rows.csv', index=False)
        for name, path in [('changed_rows.csv', directory / 'changed_rows.csv')]:
            target = run.path / name
            target.write_bytes(path.read_bytes())
            run.artifact(target)
        write_json(run.path / 'impact.json', report)
        run.artifact(run.path / 'impact.json')
        run.log_metrics({'impact': report})
        report['audit_run_id'] = run.manifest['run_id']
        write_json(directory / 'impact.json', report)
        write_json(directory / 'dataset-manifest.json', new_manifest)
        write_json(directory / 'preparation-audit.json', json.loads((root / NEW_DIRECTORY / 'audit.json').read_text()))


if __name__ == '__main__':
    main()
