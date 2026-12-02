"""Separately declared support-repair experiment with earlier-only scalar calibration."""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .archive_identity import implementation_digest
from .artifacts import load_model
from .chronology_research import FOLDS
from .data import FEATURES
from .exact_yards import clean_joint, forecast, scores
from .support_repair import ALPHA_BOUNDS, FIXED_ALPHA, KINDS, THRESHOLDS, fit_alpha, mix_predictions
from .tracking import Run, canonical, digest, register_dataset, verify, write_json

REPORT = Path('reports/support-repair-v6')
DATA = Path('data/processed/support-repair-v6')
PARENT = Path('reports/exact-yards-v5')


def implementation():
    folder = Path(__file__).parent
    names = ['support_repair.py', 'support_repair_research.py', 'exact_yards.py', 'exact_yards_data.py',
             'exact_yards_portfolio.py', 'sampling.py', 'models.py', 'v2_candidate.py', 'v2_models.py',
             'chronology_research.py', 'chronology.py', 'timing.py', 'data.py']
    return {name: implementation_digest(folder / name) for name in names}


def preserved(root):
    files = [p for p in (root / 'reports').rglob('*') if p.is_file() and REPORT.name not in p.parts]
    files += [p for p in (root / 'artifacts').glob('*') if p.is_file()]
    files += [p for p in (root / 'data/processed').rglob('*') if p.is_file() and DATA.name not in p.parts]
    for path in (root / 'experiments').glob('*/run.json'):
        m = json.loads(path.read_text())
        files += [path, path.parent / 'source.zip'] + [path.parent / name for name in m['artifacts']]
    return {str(p.relative_to(root)): digest(p) for p in sorted(set(files)) if p.is_file()}


def declare(root):
    path = root / REPORT / 'protocol.json'
    if path.exists() or (root / DATA / 'manifest.json').exists():
        raise FileExistsError('Support-repair inputs/protocol already declared')
    parent = json.loads((root / 'data/processed/exact-yards-v5/manifest.json').read_text())
    dataset = register_dataset(root, [root / f['path'] for f in parent['files']], sources=parent['sources'],
                                recipe={'version': 6, 'study': 'support_preserving_endpoint_repair',
                                        'parent_dataset_id': parent['dataset_id'],
                                        'targets': 'Exact v5 cohort bytes/eligibility and definitions; no relabeling.',
                                        'definition': parent['recipe']['definition'],
                                        'implementation': implementation()},
                                destination=root / DATA / 'manifest.json')
    p = {'version': 6, 'declared_at': datetime.now(UTC).isoformat(), 'dataset_id': dataset['dataset_id'],
         'folds': FOLDS, 'seed': 42, 'cpu_threads': 1, 'implementation': implementation(),
         'kinds': list(KINDS), 'alpha_bounds': list(ALPHA_BOUNDS), 'fixed_alpha': FIXED_ALPHA,
         'targets': parent['recipe']['definition'],
         'calibration': 'One scalar per fold minimizes actual discrete joint clean event/yard NLL on '
                        'eligible earlier-calibration rows; bounded convex derivative root, xtol1e-12. '
                        'Bounds0.001..0.25 guarantee positive support and retain>=75% donor law. '
                        'No assessment labels enter coefficient selection. Hierarchy counts and donors '
                        'are training-only; fixed earlier-calibrated v3 event/bin weights are reused.',
         'support': 'Unchanged legal action/event and event/bin probabilities, conditioned on clean mechanisms. '
                    'Nonfixed yards strictly inside goal lines and selected bin. A positive hierarchical '
                    'component assigns every feasible integer positive probability. Rule endpoints/incomplete '
                    'remain deterministic. Exhaustively verify both folds, both actions, every integer '
                    'field spot1..99, every allowed clean event/bin. No log floors or omitted zero-probability rows.',
         'comparison': 'Same exact v5 assessment keys and targets; reuse and verify baseline/hierarchy forecasts. '
                       'Calibration reuses identical eligibility/support definitions; exclusions remain explicit. '
                       'Fixed1% control, bounded calibrated repair and existing full hierarchy reference only.',
         'scores': {'primary': 'Zero-support counts and finite/infinite conditional joint event/exact-yard NLL',
                    'sharpness': 'Analytic finite-support exact-yard CRPS; interval widths and entropy',
                    'calibration': 'Threshold Brier, randomized PIT, discrete observed versus implied coverage',
                    'thresholds': list(THRESHOLDS), 'uncertainty': '2000 paired game-cluster resamples seed42'},
         'selection': {'repair_gate': 'Every feasible legal yard positive with no impossible mass, zero '
                                     'observed-mass failures in calibration/assessment and finite joint NLL '
                                     'in each fold. Paired pooled CRPS upper95CI versus donor<=+0.005 yards, '
                                     'each fold mean CRPS change<=+0.005. No>5% threshold Brier worsening '
                                     'versus donor per fold where>=50 events and>=50 nonevents.',
                       'preference': 'Choose calibrated repair if it passes repair gate and joint NLL improves '
                                     'over fixed1% in both folds with pooled paired upper95CI<0. Otherwise '
                                     'choose fixed1% if its repair gate passes; otherwise no repaired artifact.',
                       'boundary': 'New support-repair decision, not a reinterpretation of v5 promotion. '
                                   'Existing kernels/artifacts unchanged; separately named research candidate only.'},
         'limits': ['Conditional clean observed run/dropback endpoint law, not full intended-action/penalty law.',
                    'Missing targets and clean-record selection may be informative; no policy transport claim.',
                    'No timing/out-of-bounds/recovery marks are copied onto synthetic endpoints.',
                    'No2025 modeling/assessment; examined2025 boundary preserved; retrospective development only.',
                    'An active alpha bound is reported; no extension or search after assessment.'],
         'preserved': preserved(root)}
    write_json(path, p)
    write_json(root / REPORT / 'dataset-manifest.json', dataset)
    print(dataset['dataset_id'], 'protected', len(p['preserved']), flush=True)


def validate(root, p, dataset):
    if p['implementation'] != implementation() or p['dataset_id'] != dataset['dataset_id'] or p['folds'] != FOLDS:
        raise ValueError('Declared implementation, data or splits changed')
    for name, sha in p['preserved'].items():
        if digest(root / name) != sha:
            raise ValueError(f'Protected historical file changed: {name}')
    for f in dataset['files']:
        if digest(root / f['path']) != f['sha256']:
            raise ValueError('Study dataset changed')


def fold_inputs(root, fold, frame):
    meta = json.loads((root / PARENT / f'{fold["name"]}.json').read_text())
    directory = root / 'experiments' / meta['run_id']
    if verify(root, directory):
        raise ValueError('Parent fitted laws/forecasts failed verification')
    laws = load_model(directory / 'laws.joblib')
    donor = laws['donor_exact']; hierarchy = laws['hierarchical']
    support = {tuple(key) for key in meta['support']}
    groups = []
    for name in ['train', 'calibration', 'assessment']:
        g = frame[frame.season.isin(fold[name])].reset_index(drop=True)
        if name != 'train':
            mask = g.eligible.to_numpy() & np.array([(a, e) in support for a, e in zip(g.action, g.event, strict=True)])
            groups.append((g, g.loc[mask].reset_index(drop=True)))
    (cal_all, cal), (assess_all, assess) = groups
    if set(donor.kernel.donors.season.unique()) != set(fold['train']):
        raise ValueError('Donor training seasons changed')
    if set(hierarchy.training_keys.season.unique()) != set(fold['train']):
        raise ValueError('Hierarchy training seasons changed')
    for a, b in [(cal, assess), (donor.kernel.donors, cal), (donor.kernel.donors, assess)]:
        if set(a.game_id) & set(b.game_id):
            raise ValueError('Split games overlap')
    with np.load(directory / 'forecasts.npz') as stored:
        for name, expected in [('game', assess.game_id.to_numpy(dtype=str)), ('play', assess.play_id.to_numpy()),
                               ('truth', assess.exact_yards.to_numpy()), ('event', assess.event.to_numpy(dtype=str))]:
            if not np.array_equal(stored[name], expected):
                raise ValueError(f'Assessment comparison rows changed: {name}')
        assessment = {kind: {key: stored[f'{old}_{key}'] for key in
                             ['pmf', 'observed_joint', 'interpolation', 'pool_backoff']}
                      for kind, old in [('donor_exact', 'donor_exact'), ('hierarchical_control', 'hierarchical')]}
        joint_assess = stored['joint_cells']
        removed_assess = stored['removed_penalty']
    return meta, laws, cal_all, cal, assess_all, assess, assessment, joint_assess, removed_assess


def run_fold(root, dataset, p, fold, frame):
    cfg = {'protocol_sha256': digest(root / REPORT / 'protocol.json'), 'seed': 42,
           'implementation': implementation()}
    name = f'support_repair_v6_{fold["name"]}'
    for path in sorted((root / 'experiments').glob('*/run.json'), reverse=True):
        m = json.loads(path.read_text())
        if (m['name'] == name and m['status'] == 'completed' and canonical(m['config']) == canonical(cfg)
                and m['dataset']['dataset_id'] == dataset['dataset_id'] and m['splits'] == fold):
            if verify(root, path.parent):
                raise ValueError('Cached repair run failed verification')
            print('Reused', name, m['run_id'], flush=True)
            return
    with Run(root, name=name, dataset=dataset, config=cfg, splits=fold, features=FEATURES) as run:
        start = time.monotonic()
        meta, laws, cal_all, cal, assess_all, assess, prediction, joint_assess, removed = fold_inputs(root, fold, frame)
        print(name, 'calibration', len(cal), 'assessment', len(assess), flush=True)
        joint_cal, removed_cal = clean_joint(laws['donor_exact'].kernel.model.predict_joint(cal), cal)
        cal_pred = {'donor_exact': forecast(laws['donor_exact'], joint_cal, cal),
                    'hierarchical_control': forecast(laws['hierarchical'], joint_cal, cal)}
        alpha, fit = fit_alpha(cal_pred['donor_exact']['observed_joint'],
                               cal_pred['hierarchical_control']['observed_joint'])
        print('Earlier-calibrated alpha', alpha, fit['bound_active'], flush=True)
        for kind, value in [('fixed_repair', FIXED_ALPHA), ('calibrated_repair', alpha)]:
            prediction[kind] = mix_predictions(prediction['donor_exact'], prediction['hierarchical_control'], value)
            cal_pred[kind] = mix_predictions(cal_pred['donor_exact'], cal_pred['hierarchical_control'], value)
        output = {'fold': fold, 'run_id': run.manifest['run_id'], 'parent_laws_run': meta['run_id'],
                  'alpha': alpha, 'fit': fit, 'support': meta['support'], 'calibration_records': len(cal_all),
                  'calibration_statuses': cal_all.target_status.value_counts().to_dict(),
                  'calibration_eligible': int(cal_all.eligible.sum()), 'calibration_rows': len(cal),
                  'assessment_records': len(assess_all), 'assessment_statuses': assess_all.target_status.value_counts().to_dict(),
                  'assessment_rows': len(assess), 'identical_v5_assessment_rows': True,
                  'removed_penalty_mean': {'calibration': float(removed_cal.mean()), 'assessment': float(removed.mean())},
                  'calibration_metrics': {kind: scores(cal_pred[kind], cal) for kind in KINDS},
                  'assessment_metrics': {kind: scores(prediction[kind], assess) for kind in KINDS}}
        arrays = {}
        for label, preds, g, joint in [('calibration', cal_pred, cal, joint_cal),
                                      ('assessment', prediction, assess, joint_assess)]:
            arrays.update({f'{label}_{kind}_{key}': value for kind, pred in preds.items() for key, value in pred.items()})
            arrays.update({f'{label}_{key}': g[col].to_numpy(dtype=str if key in ['game', 'event', 'action'] else None)
                           for key, col in [('game', 'game_id'), ('play', 'play_id'), ('truth', 'exact_yards'),
                                            ('event', 'event'), ('action', 'action'), ('field', 'yardline_100')]})
            arrays[f'{label}_joint_cells'] = joint
        np.savez_compressed(run.path / 'forecasts.npz', **arrays)
        write_json(run.path / 'assessment.json', output)
        for name in ['forecasts.npz', 'assessment.json']:
            run.artifact(run.path / name)
        run.log_metrics({'assessment': output, 'wall_seconds': time.monotonic() - start})
        write_json(root / REPORT / f'{fold["name"]}.json', output)
        print('Completed', fold['name'], {k: (v['joint_event_exact_yard_nll'], v['exact_yard_crps'])
                                         for k, v in output['assessment_metrics'].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['declare', 'run']); args = parser.parse_args()
    root = Path.cwd()
    if args.stage == 'declare':
        declare(root)
        return
    p = json.loads((root / REPORT / 'protocol.json').read_text())
    dataset = json.loads((root / DATA / 'manifest.json').read_text())
    validate(root, p, dataset)
    frame = pd.read_parquet(root / 'data/processed/exact-yards-v5/cohort.parquet')
    if frame.season.max() >= 2025:
        raise ValueError('2025 observations excluded')
    for fold in FOLDS:
        run_fold(root, dataset, p, fold, frame)
        validate(root, p, dataset)


if __name__ == '__main__':
    main()
