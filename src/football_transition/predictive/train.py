"""Run a fixed temporal model search; freeze selection before opening the test split."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import FEATURES, MINIMAL
from .models import Empirical, Ensemble, Heads, binned_yard_crps, log_scores, score
from .tracking import Run, digest, write_json

SEED = 42
SPLITS = {'train': [2021, 2022, 2023], 'validation': [2024], 'test': [2025],
          'unit': 'whole season, grouped by game', 'selection_metric': 'joint_event_yard_bin_nll_v1',
          'test_policy': 'freeze config, refit train+validation, evaluate once'}
CANDIDATES = [
    {'name': 'action_empirical', 'kind': 'empirical', 'features': MINIMAL, 'width': 100, 'shrinkage': 100},
    {'name': 'field_empirical_5', 'kind': 'empirical', 'features': MINIMAL, 'width': 5, 'shrinkage': 100},
    {'name': 'field_empirical_10', 'kind': 'empirical', 'features': MINIMAL, 'width': 10, 'shrinkage': 200},
    {'name': 'lgbm_physical', 'kind': 'lightgbm', 'features': MINIMAL,
     'params': {'n_estimators': 220, 'num_leaves': 12, 'learning_rate': .04,
                'min_child_samples': 200, 'reg_lambda': 20}},
    {'name': 'lgbm_context', 'kind': 'lightgbm', 'features': FEATURES,
     'params': {'n_estimators': 300, 'num_leaves': 15, 'learning_rate': .035,
                'min_child_samples': 200, 'reg_lambda': 30, 'colsample_bytree': .9}},
    {'name': 'lgbm_flexible', 'kind': 'lightgbm', 'features': FEATURES,
     'params': {'n_estimators': 450, 'num_leaves': 31, 'learning_rate': .025,
                'min_child_samples': 150, 'reg_lambda': 50, 'colsample_bytree': .9}},
    {'name': 'catboost_context_onehot', 'kind': 'catboost', 'features': FEATURES, 'early_stopping': True,
     'params': {'iterations': 200, 'depth': 4, 'learning_rate': .07, 'l2_leaf_reg': 30, 'one_hot_max_size': 4096}},
]
CANDIDATES += [
    {'name': 'lgbm_normalized', 'kind': 'lightgbm', 'features': FEATURES, 'normalize_personnel': True,
     'early_stopping': True,
     'params': {'n_estimators': 260, 'num_leaves': 10, 'learning_rate': .025,
                'min_child_samples': 500, 'reg_lambda': 100, 'colsample_bytree': .9}},
    {'name': 'catboost_normalized_onehot128', 'kind': 'catboost', 'features': FEATURES, 'normalize_personnel': True,
     'early_stopping': True,
     'params': {'iterations': 260, 'depth': 5, 'learning_rate': .07, 'l2_leaf_reg': 40, 'one_hot_max_size': 128}},
]



def cache_implementation_matches(root: Path, manifest: dict, dataset_id: str) -> bool:
    current = digest(Path(__file__).with_name('models.py'))
    archived = next((f['sha256'] for f in manifest['code']['files']
                     if f['path'] in {'src/football_transition/models.py',
                                      'src/football_transition/predictive/models.py'}), None)
    if archived == current:
        return True
    path = root / 'reports/cache-compatibility.json'
    if not path.exists():
        return False
    migration = json.loads(path.read_text())
    return (migration['dataset_id'] == dataset_id and migration['current_models_sha256'] == current
            and archived in migration['compatible_models_sha256'])


def make(config: dict):
    if config['kind'] == 'empirical':
        return Empirical(config['features'], config['width'], config['shrinkage'])
    return Heads(config['features'], config['kind'], config['params'], seed=SEED,
                 normalize_personnel=config.get('normalize_personnel', False),
                 refit_iterations=config.get('refit_iterations'))


def bootstrap(frame: pd.DataFrame, delta: np.ndarray) -> dict:
    grouped = pd.DataFrame({'game': frame.game_id.to_numpy(), 'delta': delta}).groupby('game').delta.agg(['sum', 'count'])
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(grouped), size=(2000, len(grouped)))
    draws = grouped['sum'].to_numpy()[picks].sum(axis=1) / grouped['count'].to_numpy()[picks].sum(axis=1)
    return {'mean': float(delta.mean()), 'game_bootstrap_95_ci': np.quantile(draws, [.025, .975]).tolist(),
            'resamples': 2000, 'seed': SEED}


def validate_splits(frame: pd.DataFrame) -> None:
    if frame.duplicated(['game_id', 'play_id']).any():
        raise ValueError('Duplicate prepared keys')
    sets = [set(frame.loc[frame.season.isin(SPLITS[k]), 'game_id']) for k in ['train', 'validation', 'test']]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError('A game spans multiple splits')
    if any(not s for s in sets):
        raise ValueError('Empty temporal split')


def search(root: Path, frame: pd.DataFrame, dataset: dict, names: list[str] | None = None,
           freeze: bool = True) -> None:
    train = frame[frame.season.isin(SPLITS['train'])].reset_index(drop=True)
    val = frame[frame.season.isin(SPLITS['validation'])].reset_index(drop=True)
    report_dir = root / 'reports'
    report_dir.mkdir(exist_ok=True)
    rows, forecasts = [], {}
    for config in CANDIDATES:
        if names and config['name'] not in names:
            continue
        reused = False
        for existing in sorted((root / 'experiments').glob('*/run.json'), reverse=True):
            manifest = json.loads(existing.read_text())
            if (manifest['status'] != 'completed' or manifest['dataset']['dataset_id'] != dataset['dataset_id']
                    or manifest['splits'] != SPLITS or manifest['config'] != {**config, 'seed': SEED}):
                continue
            if not cache_implementation_matches(root, manifest, dataset['dataset_id']):
                continue
            scientific = ['numpy', 'pandas', 'scikit-learn', 'lightgbm', 'catboost']
            import importlib.metadata
            if any(manifest['environment']['packages'].get(p) != importlib.metadata.version(p) for p in scientific):
                continue
            forecast_path = existing.parent / 'validation.npz'
            model_path = existing.parent / 'model.joblib'
            if (digest(forecast_path) != manifest['artifacts']['validation.npz']['sha256'] or
                    digest(model_path) != manifest['artifacts']['model.joblib']['sha256']):
                raise ValueError('Cached experiment artifacts changed')
            cached = np.load(forecast_path)
            if not (np.array_equal(cached['game_id'], val.game_id.to_numpy(dtype=str)) and
                    np.array_equal(cached['play_id'], val.play_id.to_numpy())):
                raise ValueError('Cached forecast key order differs')
            joint = cached['joint']
            metrics = score(joint, val)
            effective_config = {**config, 'refit_iterations': manifest['metrics']['refit_iterations']} if config.get('early_stopping') else config
            rows.append({'name': config['name'], 'run_id': manifest['run_id'], 'config': effective_config,
                         'nll': metrics['nll'], 'event_brier': metrics['event_brier'],
                         'wall_seconds': manifest['metrics']['wall_seconds']})
            forecasts[config['name']] = joint
            print('Reused', config['name'], metrics['nll'], flush=True)
            reused = True
            break
        if reused:
            continue
        start = time.monotonic()
        print('Fitting', config['name'], len(train), flush=True)
        with Run(root, name=config['name'], dataset=dataset, config={**config, 'seed': SEED},
                 splits=SPLITS, features=config['features']) as run:
            model = make(config)
            if isinstance(model, Heads):
                model.fit(train, val if config.get('early_stopping') else None,
                          checkpoint_root=root / 'data/checkpoints')
            else:
                model.fit(train)
            effective_config = {**config, 'refit_iterations': model.training_iterations} if config.get('early_stopping') else config
            joint = model.predict_joint(val)
            metrics = score(joint, val)
            run.log_metrics({'validation_nll': metrics['nll'], 'validation': metrics,
                             'wall_seconds': time.monotonic() - start,
                             'refit_iterations': getattr(model, 'training_iterations', None),
                             'checkpoint_key': getattr(model, 'checkpoint_key', None)})
            model_path = run.path / 'model.joblib'
            joblib.dump(model, model_path, compress=3)
            run.artifact(model_path)
            np.savez_compressed(run.path / 'validation.npz', joint=joint,
                                game_id=val.game_id.to_numpy(dtype=str), play_id=val.play_id.to_numpy())
            run.artifact(run.path / 'validation.npz')
            rows.append({'name': config['name'], 'run_id': run.manifest['run_id'], 'config': effective_config,
                         'nll': metrics['nll'], 'event_brier': metrics['event_brier'],
                         'wall_seconds': time.monotonic() - start})
            forecasts[config['name']] = joint
            print(config['name'], round(metrics['nll'], 6), 'seconds', round(time.monotonic() - start), flush=True)
            write_json(report_dir / ('validation.json' if freeze else 'validation-additional.json'), {'dataset_id': dataset['dataset_id'], 'splits': SPLITS,
                                                       'candidates': rows})
    write_json(report_dir / ('validation.json' if freeze else 'validation-additional.json'),
               {'dataset_id': dataset['dataset_id'], 'splits': SPLITS, 'candidates': rows})
    if not freeze:
        return
    # Fixed 0.25 grid, tuned solely on validation. Include field baseline for shrinkage.
    ranked = sorted(rows, key=lambda r: r['nll'])
    best = {'kind': 'single', 'components': [ranked[0]], 'weights': [1.0], 'nll': ranked[0]['nll']}
    top = ranked[:3]
    for i, first in enumerate(top):
        for second in top[i + 1:]:
            for weight in [.25, .5, .75]:
                joint = weight * forecasts[first['name']] + (1 - weight) * forecasts[second['name']]
                nll = float(log_scores(joint, val).mean())
                rows.append({'name': f"{first['name']}:{weight}+{second['name']}:{1-weight}",
                             'nll': nll, 'event_brier': score(joint, val)['event_brier']})
                if nll < best['nll']:
                    best = {'kind': 'ensemble', 'components': [first, second],
                            'weights': [weight, 1 - weight], 'nll': nll}
    selection = {'dataset_id': dataset['dataset_id'], 'splits': SPLITS, 'seed': SEED,
                 'selection': best, 'candidates': rows, 'test_accessed': False}
    # Write-once selection: test command verifies this exact file's hash.
    selection_path = report_dir / 'selection.json'
    if selection_path.exists():
        raise FileExistsError('Selection already frozen; archive it before running a new protocol')
    write_json(selection_path, selection)
    print('Selected', [(x['name'], w) for x, w in zip(best['components'], best['weights'], strict=True)],
          best['nll'], flush=True)


def final_test(root: Path, frame: pd.DataFrame, dataset: dict, deploy: bool = False) -> None:
    selection_path = root / 'reports/selection.json'
    selection_hash = digest(selection_path)
    selected = json.loads(selection_path.read_text())
    if selected['dataset_id'] != dataset['dataset_id'] or selected['splits'] != SPLITS:
        raise ValueError('Selection data/protocol mismatch')
    report_path = root / 'reports/test.json'
    if report_path.exists() and not deploy:
        raise FileExistsError('Holdout already evaluated; no repeat selection on test results')
    train_years = SPLITS['train'] + SPLITS['validation'] + (SPLITS['test'] if deploy else [])
    train = frame[frame.season.isin(train_years)].reset_index(drop=True)
    config = {'selected': selected['selection'], 'seed': SEED,
              'training_seasons': train_years, 'selection_sha256': selection_hash,
              'purpose': 'deployment_refit' if deploy else 'sealed_final_test',
              'timing_recipe_sha256': digest(Path(__file__).with_name('timing.py'))}
    with Run(root, name=config['purpose'], dataset=dataset, config=config,
             splits=SPLITS, features=FEATURES) as run:
        models = []
        for component in selected['selection']['components']:
            print('Refitting', component['name'], train_years, flush=True)
            fitted = make(component['config'])
            if isinstance(fitted, Heads):
                fitted.fit(train, checkpoint_root=root / 'data/checkpoints')
            else:
                fitted.fit(train)
            models.append(fitted)
        model = Ensemble(models, selected['selection']['weights'])
        from .sampling import Kernel
        kernel = Kernel(model, train, dataset['dataset_id'], raw_root=root / 'data/raw')
        run.log_metrics({'donor_timing_coverage': kernel.timing_audit()})
        model_path = run.path / 'kernel.joblib'
        joblib.dump(kernel, model_path, compress=3)
        run.artifact(model_path)
        if not deploy:
            test = frame[frame.season.isin(SPLITS['test'])].reset_index(drop=True)
            prediction = model.predict_joint(test)
            metrics = score(prediction, test)
            metrics['scrimmage_binned_yard_crps'] = binned_yard_crps(prediction, test)
            baseline = Empirical(MINIMAL, width=100).fit(train)
            baseline_prediction = baseline.predict_joint(test)
            baseline_metrics = score(baseline_prediction, test)
            baseline_metrics['scrimmage_binned_yard_crps'] = binned_yard_crps(baseline_prediction, test)
            paired = bootstrap(test, log_scores(prediction, test) - log_scores(baseline_prediction, test))
            field_baseline = Empirical(MINIMAL, width=5, shrinkage=100).fit(train)
            field_prediction = field_baseline.predict_joint(test)
            field_metrics = score(field_prediction, test)
            field_metrics['scrimmage_binned_yard_crps'] = binned_yard_crps(field_prediction, test)
            paired_field = bootstrap(test, log_scores(prediction, test) - log_scores(field_prediction, test))
            run.log_metrics({'test_nll': metrics['nll'], 'test': metrics, 'baseline': baseline_metrics,
                             'paired_nll_delta_vs_action_baseline': paired,
                             'field_baseline': field_metrics, 'paired_nll_delta_vs_field_baseline': paired_field})
            report = {'dataset_id': dataset['dataset_id'], 'selection_sha256': selection_hash,
                      'run_id': run.manifest['run_id'], 'training_seasons': train_years,
                      'test_seasons': SPLITS['test'], 'model': metrics, 'baseline': baseline_metrics,
                      'donor_timing_coverage': kernel.timing_audit(),
                      'paired_nll_delta_vs_action_baseline': paired,
                      'field_baseline': field_metrics, 'paired_nll_delta_vs_field_baseline': paired_field,
                      'baseline_configs': {'action': {'width': 100, 'shrinkage': 100},
                                           'field': {'width': 5, 'shrinkage': 100}},
                      'kernel_path': str(model_path.relative_to(root))}
            write_json(report_path, report)
            np.savez_compressed(run.path / 'test.npz', joint=prediction,
                                game_id=test.game_id.to_numpy(dtype=str), play_id=test.play_id.to_numpy())
            run.artifact(run.path / 'test.npz')
            print('Final test', metrics['nll'], 'baseline', baseline_metrics['nll'], flush=True)
        write_json(root / 'reports' / ('deployment.json' if deploy else 'evaluated_model.json'),
                   {'run_id': run.manifest['run_id'], 'dataset_id': dataset['dataset_id'],
                    'kernel_path': str(model_path.relative_to(root)), 'training_seasons': train_years,
                    'independent_test_available_for_these_weights': not deploy})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['fit', 'search', 'test', 'deploy'])
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--candidates', nargs='+')
    parser.add_argument('--extend-validation', action='store_true',
                        help='Archive selection and expand search, only before holdout evaluation')
    args = parser.parse_args()
    root = args.root.resolve()
    dataset = json.loads((root / 'data/processed/manifest.json').read_text())
    if dataset['recipe'].get('version', 1) < 2:
        raise ValueError('This v1 preparation is superseded by the chronology correction. '
                         'Use chronology_research with the corrected dataset, or archived source for historical reproduction.')
    for f in dataset['files']:
        if digest(root / f['path']) != f['sha256']:
            raise ValueError(f"Data integrity failure: {f['path']}")
    frame = pd.read_parquet(root / 'data/processed/plays.parquet')
    validate_splits(frame)
    if args.stage in ['search', 'fit']:
        if args.stage == 'fit' and (root / 'reports/test.json').exists():
            parser.error('No additional fitting for selection after holdout evaluation')
        if args.stage == 'search' and (root / 'reports/selection.json').exists():
            if not args.extend_validation or (root / 'reports/test.json').exists():
                parser.error('Selection frozen; extension allowed only before holdout evaluation')
            previous = root / 'reports/selection.json'
            previous.rename(previous.with_name(f'selection-before-{digest(previous)[:12]}.json'))
        search(root, frame, dataset, args.candidates, freeze=args.stage == 'search')
    else:
        final_test(root, frame, dataset, deploy=args.stage == 'deploy')


if __name__ == '__main__':
    main()
