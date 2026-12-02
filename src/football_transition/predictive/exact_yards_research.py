"""Predeclared, one-thread exact-yard completion ablation; fixed event/bin forecasts."""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .artifacts import load_model
from .chronology_research import FOLDS
from .data import FEATURES
from .exact_yards import KINDS, DonorExact, WithinBin, clean_joint, forecast, scores, supported_events
from .exact_yards_data import DATA, DEFINITION, REPORT
from .sampling import Kernel
from .tracking import Run, canonical, digest, verify, write_json
from .v2_candidate import FrozenMixture


def implementation():
    folder = Path(__file__).parent
    return {name: digest(folder / name) for name in ['exact_yards.py', 'exact_yards_data.py', 'sampling.py',
                                                    'data.py', 'models.py', 'timing.py', 'chronology.py']}


def preserved(root):
    files = [p for p in (root / 'reports').rglob('*') if p.is_file() and REPORT.name not in p.parts]
    files += [p for p in (root / 'artifacts').glob('*') if p.is_file()]
    files += [p for p in (root / 'data/processed').rglob('*') if p.is_file() and DATA.name not in p.parts]
    for path in (root / 'experiments').glob('*/run.json'):
        m = json.loads(path.read_text())
        files += [path, path.parent / 'source.zip'] + [path.parent / name for name in m['artifacts']]
    return {str(p.relative_to(root)): digest(p) for p in sorted(set(files)) if p.is_file()}


def validate(root, protocol, dataset):
    if protocol['dataset_id'] != dataset['dataset_id'] or protocol['implementation'] != implementation():
        raise ValueError('Declared data or implementation changed')
    if protocol['folds'] != FOLDS:
        raise ValueError('Folds changed')
    for name, sha in protocol['preserved'].items():
        if digest(root / name) != sha:
            raise ValueError(f'Protected file changed: {name}')
    for item in dataset['files']:
        if digest(root / item['path']) != item['sha256']:
            raise ValueError(f'Dataset changed: {item["path"]}')


def declare(root, dataset):
    return {'version': 5, 'declared_at': datetime.now(UTC).isoformat(), 'dataset_id': dataset['dataset_id'],
            'folds': FOLDS, 'cpu_threads': 1, 'seed': 42, 'implementation': implementation(),
            'definition': DEFINITION, 'kinds': list(KINDS),
            'parameters': {'parent_uniform_count_per_integer': .5, 'event_parent_pseudoplays': 20,
                           'field_bucket_yards': 10, 'field_parent_pseudoplays': 50,
                           'nonfixed_train_event_support': 20},
            'calibration': 'Reuse fixed chronology-v3 earlier-calibrated action-unshrunk weights. '
                           'No new completion tuning; all hyperparameters declared here.',
            'baseline': 'Analytic finite-support pushforward of unchanged Kernel.sample; integer field and donor '
                        'support checked. Feasibility-if-any, timing preference>=5, wall-proxy preference>=5, '
                        'exp(-field_distance/8) weights, same-event/global backoff, integer-uniform fallback. '
                        'Scoring endpoints use query geometry; incompletions0. Timing fields are only donor '
                        'selection variables; no claim they validate elapsed duration.',
            'scores': 'Exact marginal yard CRPS over integer grid[-100,100]. Conditional clean-event/yard '
                      'discrete joint NLL, no clipping: any zero probability produces infinite mean (JSONnull '
                      'with explicit flag/count). All cohort rows retained. Threshold Brier at -10,0,5,10,20,40 '
                      'yards, per-action/event and field group calibration. Paired game-cluster bootstrap2000.',
            'selection': 'Keep baseline unless completion CRPS improves in both folds and pooled paired '
                         'upper95CI<-.005 yards, with no>5% threshold-Brier worsening where observed>=50 '
                         'and non-events>=50. Prefer hierarchical unless field-shrunk also improves both '
                         'folds versus hierarchy and upper95CI<-.002; apply same guards. Joint NLL is '
                         'reported without suppressing infinities; no promotion if a completion creates '
                         'zero probability where baseline was positive. These are retrospective developments.',
            'preserved': preserved(root)}


def base_kernel(root, fold, all_rows):
    metadata = json.loads((root / f'reports/chronology-v3/{fold["name"]}.json').read_text())
    components = ['physical', 'context', 'field_prior']
    models = []
    for c in components:
        directory = root / 'experiments' / metadata['base_runs'][c]
        if verify(root, directory):
            raise ValueError('Base component failed integrity')
        models.append(load_model(directory / 'model.joblib'))
    model = FrozenMixture(models, metadata['unshrunk_weights']['by_action'])
    train = all_rows[all_rows.season.isin(fold['train'])].reset_index(drop=True)
    parent_id = json.loads((root / 'data/processed/chronology-v3/manifest.json').read_text())['dataset_id']
    kernel = Kernel(model, train, parent_id, raw_root=root / 'data/raw')
    assessment = all_rows[all_rows.season.isin(fold['assessment'])].reset_index(drop=True)
    directory = root / 'experiments' / metadata['run_id']
    if verify(root, directory):
        raise ValueError('Saved mechanism forecasts failed integrity')
    with np.load(directory / 'assessment_forecasts.npz') as stored:
        if not (np.array_equal(stored['game'], assessment.game_id.to_numpy(dtype=str)) and
                np.array_equal(stored['play'], assessment.play_id.to_numpy())):
            raise ValueError('Mechanism forecast row mismatch')
        joint = stored['action_unshrunk_control'].astype(float)
    return kernel, joint, metadata


def run_fold(root, dataset, protocol, fold, frame):
    name = f'exact_yards_v5_{fold["name"]}'
    cfg = {'protocol_sha256': digest(root / REPORT / 'protocol.json'), 'implementation': implementation(),
           'runner_sha256': digest(Path(__file__)), 'seed': 42}
    for path in sorted((root / 'experiments').glob('*/run.json'), reverse=True):
        m = json.loads(path.read_text())
        if (m['name'] == name and m['status'] == 'completed' and canonical(m['config']) == canonical(cfg)
                and m['dataset']['dataset_id'] == dataset['dataset_id'] and m['splits'] == fold):
            if verify(root, path.parent):
                raise ValueError('Cached exact-yard run corrupted')
            print('Reused', name, m['run_id'], flush=True)
            return
    with Run(root, name=name, dataset=dataset, config=cfg, splits=fold, features=FEATURES) as run:
        started = time.monotonic()
        train = frame[frame.season.isin(fold['train'])].reset_index(drop=True)
        support = supported_events(train)
        assessment_all = frame[frame.season.isin(fold['assessment'])].reset_index(drop=True)
        keep = assessment_all.eligible.to_numpy() & np.array([
            (a, e) in support for a, e in zip(assessment_all.action, assessment_all.event, strict=True)])
        assessment = assessment_all.loc[keep].reset_index(drop=True)
        if set(train.game_id) & set(assessment.game_id) or max(train.season) >= 2025:
            raise ValueError('Temporal leakage')
        kernel, joint_all, meta = base_kernel(root, fold, frame)
        joint, removed = clean_joint(joint_all[keep], assessment)
        # Replay the actual model, rather than assuming saved joint arrays match the loaded kernel.
        check = assessment.iloc[np.linspace(0, len(assessment) - 1, 60, dtype=int)]
        replay, _ = clean_joint(kernel.model.predict_joint(check), check)
        np.testing.assert_allclose(replay, joint[np.linspace(0, len(assessment) - 1, 60, dtype=int)], atol=2e-7)
        laws = {'donor_exact': DonorExact(kernel), 'hierarchical': WithinBin('hierarchical').fit(train),
                'field_shrunk': WithinBin('field_shrunk').fit(train)}
        forecasts = {}
        output = {'fold': fold, 'run_id': run.manifest['run_id'], 'mechanism_source_run': meta['run_id'],
                  'component_runs': meta['base_runs'], 'weights': meta['unshrunk_weights'],
                  'training_donors': len(train), 'training_clean_labels': int(train.eligible.sum()),
                  'support': sorted([list(k) for k in support]), 'assessment_records': len(assessment_all),
                  'assessment_statuses': assessment_all.target_status.value_counts().to_dict(),
                  'eligible_labels': int(assessment_all.eligible.sum()), 'matched_rows': len(assessment),
                  'unsupported_eligible': int(assessment_all.eligible.sum()) - len(assessment),
                  'removed_penalty_probability': {'mean': float(removed.mean()), 'max': float(removed.max())},
                  'metrics': {}, 'groups': {}}
        print(name, 'train', len(train), 'assessment', len(assessment), flush=True)
        for kind, law in laws.items():
            prediction = forecast(law, joint, assessment)
            forecasts[kind] = prediction
            output['metrics'][kind] = scores(prediction, assessment)
            output['groups'][kind] = {}
            for grouping in [('action',), ('action', 'event')]:
                for key, idx in assessment.groupby(list(grouping), observed=True).indices.items():
                    output['groups'][kind]['|'.join(key if isinstance(key, tuple) else (key,))] = scores(
                        {k: v[idx] for k, v in prediction.items()}, assessment.iloc[idx])
            print(kind, output['metrics'][kind], flush=True)
        # Cache-free models: prediction caches are reproducible, not trained parameters.
        for law in laws.values():
            law.cache.clear()
        joblib.dump(laws, run.path / 'laws.joblib', compress=3)
        arrays = {f'{kind}_{k}': v for kind, pred in forecasts.items() for k, v in pred.items()}
        np.savez_compressed(run.path / 'forecasts.npz', **arrays, joint_cells=joint, removed_penalty=removed,
                            game=assessment.game_id.to_numpy(dtype=str), play=assessment.play_id.to_numpy(),
                            truth=assessment.exact_yards.to_numpy(), event=assessment.event.to_numpy(dtype=str),
                            action=assessment.action.to_numpy(dtype=str), field=assessment.yardline_100.to_numpy())
        write_json(run.path / 'assessment.json', output)
        for name in ['laws.joblib', 'forecasts.npz', 'assessment.json']:
            run.artifact(run.path / name)
        run.log_metrics({'assessment': output, 'wall_seconds': time.monotonic() - started})
        write_json(root / REPORT / f'{fold["name"]}.json', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['declare', 'run'])
    args = parser.parse_args()
    root = Path.cwd()
    dataset = json.loads((root / DATA / 'manifest.json').read_text())
    path = root / REPORT / 'protocol.json'
    if args.stage == 'declare':
        if path.exists():
            raise FileExistsError('Protocol already declared')
        write_json(path, declare(root, dataset))
        return
    p = json.loads(path.read_text())
    validate(root, p, dataset)
    frame = pd.read_parquet(root / DATA / 'cohort.parquet')
    for fold in FOLDS:
        run_fold(root, dataset, p, fold, frame)
        validate(root, p, dataset)


if __name__ == '__main__':
    main()
