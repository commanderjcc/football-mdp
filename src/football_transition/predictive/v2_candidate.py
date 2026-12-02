"""Package a guard-passing retrospective candidate without replacing v1 deployment."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .artifacts import load_model
from .data import ACTIONS, FEATURES
from .models import log_scores
from .sampling import Kernel
from .tracking import Run, digest, verify, write_json
from .v2_research import validate_protocol


class FrozenMixture:
    """Caller supplies original physical inputs; components derive their own features."""
    features = FEATURES

    def __init__(self, models, weights):
        self.models = list(models)
        self.weights = {a: tuple(float(w) for w in weights[a]) for a in ACTIONS}
        for action in ACTIONS:
            w = np.asarray(self.weights[action])
            if len(w) != len(models) or np.any(w < 0) or not np.isclose(w.sum(), 1):
                raise ValueError('Invalid frozen mixture weights')

    def predict_joint(self, frame):
        if not frame.action.isin(ACTIONS).all():
            raise ValueError('Unsupported action')
        result = None
        for i, model in enumerate(self.models):
            p = model.predict_joint(frame)
            w = frame.action.map(lambda a, i=i: self.weights[a][i]).to_numpy()
            term = p * w[:, None, None]
            result = term if result is None else result + term
        return result


def main():
    root = Path.cwd()
    directory = root / 'reports/v2'
    summary = json.loads((directory / 'summary.json').read_text())
    dataset = json.loads((root / 'data/processed/manifest.json').read_text())
    validate_protocol(root, summary['protocol'], dataset)
    name = summary['promotion']
    if name == 'retain_v1':
        print('No candidate passes the declared guards; v1 is retained.')
        return
    fold = summary['protocol']['folds'][-1]
    assessment = json.loads((directory / f"{fold['name']}.json").read_text())
    if name in ['global_calibrated', 'action_shrunk', 'action_unshrunk_control']:
        components = ['physical', 'context', 'field_prior']
        metadata = assessment['unshrunk_weights'] if name == 'action_unshrunk_control' else assessment['weights']
        weights = ({a: metadata['global'] for a in ACTIONS} if name == 'global_calibrated'
                   else metadata['by_action'])
    elif name == 'fixed_prior10':
        components = ['physical', 'context', 'field_prior']
        weights = {a: [.45, .45, .10] for a in ACTIONS}
    else:
        components = ['physical', name.removesuffix('_blend')]
        weights = {a: [.5, .5] for a in ACTIONS}
    models = []
    for component in components:
        run_path = root / 'experiments' / assessment['base_runs'][component]
        if verify(root, run_path):
            raise ValueError('Component artifact integrity failure')
        models.append(load_model(run_path / 'model.joblib'))
    model = FrozenMixture(models, weights)
    frame = pd.read_parquet(root / 'data/processed/plays.parquet', filters=[('season', '<=', 2024)])
    later = frame[frame.season.isin(fold['assessment'])].reset_index(drop=True)
    actual = float(log_scores(model.predict_joint(later), later).mean())
    expected = assessment['metrics'][name]['nll']
    if not np.isclose(actual, expected, atol=2e-6):
        raise ValueError(f'Frozen artifact fails forecast replay: {actual} versus {expected}')
    train = frame[frame.season.isin(fold['train'])].reset_index(drop=True)
    cfg = {'purpose': 'retrospective_development_candidate_not_deployed', 'selected': name,
           'source_assessment_run': assessment['run_id'], 'component_runs': assessment['base_runs'],
           'components': components, 'weights': weights, 'protocol_sha256': digest(directory / 'protocol.json'),
           'summary_sha256': digest(directory / 'summary.json'), 'seed': 42,
           'training_seasons': fold['train'], 'calibration_seasons': fold['calibration'],
           'assessment_seasons': fold['assessment'], 'new_untouched_test': None}
    with Run(root, name='v2_development_candidate', dataset=dataset, config=cfg,
             splits=fold, features=FEATURES) as run:
        kernel = Kernel(model, train, dataset['dataset_id'], raw_root=root / 'data/raw')
        checks = 0
        for action in ACTIONS:
            for y in [1, 50, 99]:
                for sample in kernel.sample({'action': action, 'yardline_100': y}, n=10, seed=42):
                    delta = sample['ball_displacement']
                    assert delta is None or y-100 <= delta <= y
                    checks += 1
        destination = run.path / 'kernel.joblib'
        joblib.dump(kernel, destination, compress=3)
        run.artifact(destination)
        run.log_metrics({'assessment_replay_nll': actual, 'sample_bound_checks': checks,
                         'donor_timing': kernel.timing_audit()})
        metadata = {**cfg, 'run_id': run.manifest['run_id'], 'kernel_path': str(destination.relative_to(root)),
                    'kernel_sha256': digest(destination), 'assessment_replay_nll': actual,
                    'sample_bound_checks': checks, 'deployed': False,
                    'warning': 'Retrospective candidate for further validation. Not refitted on2025; '
                               'does not replace either v1 kernel or reproduce v1 test conditions.'}
        write_json(directory / 'candidate.json', metadata)
    validate_protocol(root, summary['protocol'], dataset)
    print(destination)


if __name__ == '__main__':
    main()
