"""Chronology-corrected bounded refits on preserved pre-2025 development folds."""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import FEATURES, MINIMAL
from .models import Empirical, log_scores, score
from .tracking import Run, digest, verify, write_json
from .train import bootstrap
from .v2_models import (
    DEFINITIONS,
    ActionWeights,
    ResearchHeads,
    covered,
    derived,
    diagnostics,
)

FOLDS = [
    {'name': 'assess_2023', 'train': [2021], 'calibration': [2022], 'assessment': [2023]},
    {'name': 'assess_2024', 'train': [2021, 2022], 'calibration': [2023], 'assessment': [2024]},
]
CAT = {'iterations': 260, 'depth': 5, 'learning_rate': .07, 'l2_leaf_reg': 40, 'one_hot_max_size': 128}
LGB = {'n_estimators': 220, 'num_leaves': 12, 'learning_rate': .04, 'min_child_samples': 200, 'reg_lambda': 20}
CANDIDATES = [
    {'name': 'physical', 'kind': 'lightgbm', 'features': MINIMAL, 'params': LGB, 'normalize_personnel': False},
    {'name': 'context', 'kind': 'catboost', 'features': FEATURES, 'params': CAT, 'normalize_personnel': True},
    {'name': 'field_prior', 'kind': 'empirical', 'features': MINIMAL, 'width': 5, 'shrinkage': 100},
]
PREDICTORS = ['v1_fixed', 'fixed_prior10', 'global_calibrated', 'action_shrunk', 'action_unshrunk_control']

SEED = 42


def dependencies() -> dict:
    root = Path(__file__).parent
    return {p: digest(root / p) for p in ['data.py', 'models.py', 'v2_models.py', 'chronology.py', 'timing.py']}


def preserved(root: Path) -> dict:
    files = [p for p in (root / 'reports').rglob('*')
             if p.is_file() and 'chronology-v3' not in p.relative_to(root / 'reports').parts]
    files += list((root / 'artifacts').glob('*'))
    files += [root / 'data/processed' / p for p in ['manifest.json', 'audit.json', 'plays.parquet']]
    old_id = json.loads((root / 'data/processed/manifest.json').read_text())['dataset_id']
    for path in (root / 'experiments').glob('*/run.json'):
        manifest = json.loads(path.read_text())
        if manifest['dataset']['dataset_id'] != old_id:
            continue
        files.append(path)
        if (path.parent / 'source.zip').exists():
            files.append(path.parent / 'source.zip')
        files += [path.parent / name for name in manifest['artifacts']]
    return {str(path.relative_to(root)): digest(path) for path in sorted(set(files)) if path.is_file()}


def protocol(root: Path, dataset: dict) -> dict:
    return {'version': 3, 'declared_at': datetime.now(UTC).isoformat(), 'folds': FOLDS,
            'dataset_id': dataset['dataset_id'], 'seed': SEED, 'cpu_threads_per_fit': 1,
            'candidates': CANDIDATES, 'predictors': PREDICTORS,
            'feature_definitions': DEFINITIONS, 'dependencies': dependencies(),
            'calibration': {'global_l2_pseudoplays': 200, 'action_l2_pseudoplays': 500,
                            'action_minimum_plays': 100, 'unshrunk_control_minimum': 100,
                            'component_order': ['physical', 'context', 'field_prior'],
                            'fixed_prior10_weights': [.45, .45, .10]},
            'rules': ['Use only prepared season<=2024 rows; never assess, calibrate or select on 2025.',
                      'Base models are frozen between calibration and assessment; no validation early stopping.',
                      'V1 architecture/hyperparameters are historical choices; these are retrospective development folds, not untouched tests.',
                      'All features compared on identical assessment keys plus a common pre-snap coverage subset.',
                      'Two useful existing boosted configurations and one empirical prior per fold; no feature or parameter grid.'],
            'promotion': {'pooled_delta_ci_upper_less_than': -.002,
                          'every_fold_nll_delta_less_than': 0,
                          'rare_brier_relative_degradation_limit': .05,
                          'rare_brier_guard_minimum_events': 50,
                          'fallback': 'retain_corrected_fixed_blend',
                          'caveat': 'Retrospective, multiple-comparison development evidence; no new untouched final test.'},
            'legacy_preserved': preserved(root),
            'correction_impact_sha256': digest(root / 'reports/chronology-v3/impact.json')}


def validate_protocol(root: Path, p: dict, dataset: dict):
    if p['folds'] != FOLDS or p['candidates'] != CANDIDATES or p['feature_definitions'] != DEFINITIONS:
        raise ValueError('Declared protocol differs from implementation')
    if p['dataset_id'] != dataset['dataset_id'] or p['dependencies'] != dependencies():
        raise ValueError('Dataset/model definitions changed after declaration')
    for name, sha in p['legacy_preserved'].items():
        if digest(root / name) != sha:
            raise ValueError(f'Legacy preservation failure: {name}')
    for fold in FOLDS:
        assert max(fold['train']) < min(fold['calibration']) < min(fold['assessment']) < 2025


def base_run(root, dataset, p, fold, config, train, calibration, assessment):
    name = f"chronology_v3_{fold['name']}_{config['name']}"
    cfg = {'candidate': config, 'protocol_sha256': digest(root / 'reports/chronology-v3/protocol.json'),
           'seed': SEED, 'runner_sha256': digest(Path(__file__)), 'dependencies': dependencies()}
    for path in sorted((root / 'experiments').glob('*/run.json'), reverse=True):
        m = json.loads(path.read_text())
        if (m['name'] != name or m['status'] != 'completed' or m['config'] != cfg or
                m['dataset']['dataset_id'] != dataset['dataset_id'] or m['splits'] != fold):
            continue
        if verify(root, path.parent):
            raise ValueError(f'Cached run integrity failure: {path}')
        with np.load(path.parent / 'forecasts.npz') as stored:
            for label, frame in [('calibration', calibration), ('assessment', assessment)]:
                if not (np.array_equal(stored[f'{label}_game'], frame.game_id.to_numpy(dtype=str)) and
                        np.array_equal(stored[f'{label}_play'], frame.play_id.to_numpy())):
                    raise ValueError('Forecast key/order mismatch')
            cal, assess = stored['calibration'], stored['assessment']
        print('Reused', name, flush=True)
        return cal, assess, m['run_id']
    with Run(root, name=name, dataset=dataset, config=cfg, splits=fold, features=config['features']) as run:
        started = time.monotonic()
        print('Fitting', name, len(train), 'one CPU thread', flush=True)
        if config['kind'] == 'empirical':
            model = Empirical(config['features'], config['width'], config['shrinkage']).fit(train)
        else:
            model = ResearchHeads(config['features'], config['kind'], config['params'], seed=SEED,
                                  normalize_personnel=config['normalize_personnel'])
            model.fit(train, checkpoint_root=root / 'data/checkpoints-chronology-v3' / digest(Path(__file__).with_name('v2_models.py')))
        cal, assess = model.predict_joint(calibration), model.predict_joint(assessment)
        run.log_metrics({'calibration_nll': float(log_scores(cal, calibration).mean()),
                         'assessment_nll': float(log_scores(assess, assessment).mean()),
                         'wall_seconds': time.monotonic() - started,
                         'feature_coverage': {c: float(derived(assessment)[c].ne(-999).mean())
                                              for c in config['features'] if c.startswith('v2_')}})
        model_path = run.path / 'model.joblib'
        joblib.dump(model, model_path, compress=3)
        run.artifact(model_path)
        prediction_path = run.path / 'forecasts.npz'
        np.savez_compressed(prediction_path, calibration=cal, assessment=assess,
                            calibration_game=calibration.game_id.to_numpy(dtype=str),
                            calibration_play=calibration.play_id.to_numpy(),
                            assessment_game=assessment.game_id.to_numpy(dtype=str),
                            assessment_play=assessment.play_id.to_numpy())
        run.artifact(prediction_path)
        print(name, run.manifest['metrics']['assessment_nll'], 'seconds', round(time.monotonic()-started), flush=True)
        return cal, assess, run.manifest['run_id']


def run_fold(root, dataset, p, fold, frames):
    train = frames[frames.season.isin(fold['train'])].reset_index(drop=True)
    calibration = frames[frames.season.isin(fold['calibration'])].reset_index(drop=True)
    assessment = frames[frames.season.isin(fold['assessment'])].reset_index(drop=True)
    groups = [set(f.game_id) for f in [train, calibration, assessment]]
    assert all(not groups[i] & groups[j] for i in range(3) for j in range(i))
    cal, assess, ids = {}, {}, {}
    for config in CANDIDATES:
        cal[config['name']], assess[config['name']], ids[config['name']] = base_run(
            root, dataset, p, fold, config, train, calibration, assessment)
    components = ['physical', 'context', 'field_prior']
    predictions_cal = [cal[c] for c in components]
    predictions_assess = [assess[c] for c in components]
    fitted = ActionWeights().fit(predictions_cal, calibration)
    unshrunk = ActionWeights().fit(predictions_cal, calibration, strength=0)
    forecasts = {
        'v1_fixed': .5 * assess['physical'] + .5 * assess['context'],
        'fixed_prior10': .45 * assess['physical'] + .45 * assess['context'] + .10 * assess['field_prior'],
        'global_calibrated': fitted.mix(predictions_assess, assessment, global_only=True),
        'action_shrunk': fitted.mix(predictions_assess, assessment),
        'action_unshrunk_control': unshrunk.mix(predictions_assess, assessment),
    }
    coverage = covered(assessment)
    cfg = {'protocol_sha256': digest(root / 'reports/chronology-v3/protocol.json'),
           'runner_sha256': digest(Path(__file__)), 'base_runs': ids, 'seed': SEED,
           'feature_definitions': DEFINITIONS, 'cpu_threads': 1}
    with Run(root, name=f"chronology_v3_{fold['name']}_assessment", dataset=dataset, config=cfg, splits=fold,
             features=FEATURES) as run:
        output = {'fold': fold, 'run_id': run.manifest['run_id'], 'base_runs': ids,
                  'assessment_rows': len(assessment), 'common_coverage_rows': int(coverage.sum()),
                  'weights': fitted.metadata(), 'unshrunk_weights': unshrunk.metadata(),
                  'metrics': {}, 'paired_comparisons': {}}
        base_loss = log_scores(forecasts['v1_fixed'], assessment)
        for name, forecast in forecasts.items():
            if not np.allclose(forecast.sum(axis=(1, 2)), 1, atol=1e-5):
                raise ValueError('Mixture not normalized')
            metrics = score(forecast, assessment)
            metrics['common_coverage'] = score(forecast[coverage], assessment.loc[coverage])
            metrics['rare_tail'] = diagnostics(forecast, assessment)
            output['metrics'][name] = metrics
            output['paired_comparisons'][name] = bootstrap(assessment, log_scores(forecast, assessment) - base_loss)
            print(fold['name'], name, round(metrics['nll'], 6), flush=True)
        for first, control in [('action_shrunk', 'global_calibrated'),
                               ('action_shrunk', 'action_unshrunk_control')]:
            output['paired_comparisons'][f'{first}_minus_{control}'] = bootstrap(
                assessment, log_scores(forecasts[first], assessment) - log_scores(forecasts[control], assessment))
        run.log_metrics({'assessment_nll': output['metrics']['action_shrunk']['nll'], 'assessment': output})
        write_json(run.path / 'assessment.json', output)
        run.artifact(run.path / 'assessment.json')
        np.savez_compressed(run.path / 'assessment_forecasts.npz', **forecasts,
                            game=assessment.game_id.to_numpy(dtype=str), play=assessment.play_id.to_numpy())
        run.artifact(run.path / 'assessment_forecasts.npz')
        directory = root / 'reports/chronology-v3'
        write_json(directory / f"{fold['name']}.json", output)
        return output, {n: log_scores(f, assessment) for n, f in forecasts.items()}, assessment


def summarize(root, p, outputs, losses, frames):
    frame = pd.concat(frames, ignore_index=True)
    base = np.concatenate([x['v1_fixed'] for x in losses])
    summary = {'protocol': p, 'assessment_rows': len(frame), 'candidates': {},
               'evidence_kind': 'retrospective chronological development, not an untouched test',
               'promotion': 'retain_corrected_fixed_blend', 'legacy_preservation_verified': True}
    for name in PREDICTORS:
        loss = np.concatenate([x[name] for x in losses])
        paired = bootstrap(frame, loss - base)
        fold_delta = [o['paired_comparisons'][name]['mean'] for o in outputs]
        # Fixed guard across rare event and tail Brier metrics where >=50 observed events.
        guarded = []
        for output in outputs:
            for metric, value in output['metrics'][name]['rare_tail'].items():
                control = output['metrics']['v1_fixed']['rare_tail'][metric]
                if value['observed_count'] >= 50 and value['brier'] > 1.05 * control['brier']:
                    guarded.append({'fold': output['fold']['name'], 'metric': metric,
                                    'relative_change': value['brier'] / control['brier'] - 1})
        passes = (name != 'v1_fixed' and paired['game_bootstrap_95_ci'][1] < -.002 and
                  all(d < 0 for d in fold_delta) and not guarded)
        common_loss, common_base = [], []
        for values, f in zip(losses, frames, strict=True):
            c = covered(f)
            common_loss.append(values[name][c])
            common_base.append(values['v1_fixed'][c])
        summary['candidates'][name] = {'nll': float(loss.mean()), 'delta_vs_v1': paired,
                                       'fold_deltas': fold_delta, 'rare_tail_guard_failures': guarded,
                                       'passes_predeclared_promotion_guard': passes,
                                       'common_coverage_nll': float(np.concatenate(common_loss).mean()),
                                       'common_coverage_delta': float((np.concatenate(common_loss) -
                                                                       np.concatenate(common_base)).mean())}
    accepted = [n for n, x in summary['candidates'].items() if x['passes_predeclared_promotion_guard']]
    if accepted:
        summary['promotion'] = min(accepted, key=lambda n: summary['candidates'][n]['nll'])
    write_json(root / 'reports/chronology-v3/summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['declare', 'run'])
    args = parser.parse_args()
    root = Path.cwd()
    dataset = json.loads((root / 'data/processed/chronology-v3/manifest.json').read_text())
    destination = root / 'reports/chronology-v3/protocol.json'
    if args.stage == 'declare':
        if destination.exists():
            raise FileExistsError('Protocol already declared')
        write_json(destination, protocol(root, dataset))
        print(destination)
        return
    p = json.loads(destination.read_text())
    validate_protocol(root, p, dataset)
    for f in dataset['files']:
        if digest(root / f['path']) != f['sha256']:
            raise ValueError('Dataset bytes changed')
    frames = pd.read_parquet(root / 'data/processed/chronology-v3/plays.parquet', filters=[('season', '<=', 2024)])
    assert frames.season.max() < 2025
    coverage = {}
    for year, f in frames.groupby('season'):
        coverage[str(year)] = {'rows': len(f), 'common_coverage_rows': int(covered(f).sum()),
                               'by_action': {a: {'rows': len(g), 'common_coverage_rows': int(covered(g).sum())}
                                             for a, g in f.groupby('action')},
                               'derived_feature_coverage': {c: float(derived(f)[c].ne(-999).mean())
                                                            for c in DEFINITIONS if c.startswith('v2_')}}
    write_json(root / 'reports/chronology-v3/coverage.json', coverage)
    outputs, losses, assessments = [], [], []
    for fold in FOLDS:
        output, loss, assessment = run_fold(root, dataset, p, fold, frames)
        outputs.append(output)
        losses.append(loss)
        assessments.append(assessment)
    validate_protocol(root, p, dataset)
    result = summarize(root, p, outputs, losses, assessments)
    print('Development decision:', result['promotion'], flush=True)


if __name__ == '__main__':
    main()
