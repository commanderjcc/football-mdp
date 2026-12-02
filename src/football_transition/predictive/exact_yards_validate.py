"""Reference-sampler checks and a separately versioned exact-endpoint artifact."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np

from .artifacts import load_model
from .exact_yards import CLEAN_EVENTS, GRID, clean_joint, forecast
from .exact_yards_data import DATA, REPORT
from .exact_yards_portfolio import ExactYardPortfolio
from .exact_yards_research import validate
from .tracking import Run, digest, verify, write_json


def main():
    root = Path.cwd(); folder = root / REPORT
    if (folder / 'candidate.json').exists():
        raise FileExistsError('Refusing to overwrite exact-yard artifact')
    protocol = json.loads((folder / 'protocol.json').read_text())
    dataset = json.loads((root / DATA / 'manifest.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    validate(root, protocol, dataset)
    fold = protocol['folds'][-1]
    assessment = json.loads((folder / f'{fold["name"]}.json').read_text())
    laws_path = root / 'experiments' / assessment['run_id'] / 'laws.joblib'
    if verify(root, laws_path.parent):
        raise ValueError('Trained exact-yard law integrity failure')
    laws = load_model(laws_path)
    baseline = laws['donor_exact']; kernel = baseline.kernel
    config = {'protocol_sha256': digest(folder / 'protocol.json'),
              'validator_sha256': digest(Path(__file__)), 'selected': summary['promotion'],
              'laws_run': assessment['run_id'], 'laws_sha256': digest(laws_path), 'seed': 42,
              'monte_carlo_n_per_context': 5000, 'mc_family_error_probability': .01}
    with Run(root, name='exact_yards_v5_validate_portfolio', dataset=dataset, config=config,
             splits=fold, features=kernel.model.features) as run:
        checks = []
        # Monte Carlo is a verification of the derived PMF, never its score estimator.
        for action in ['run', 'dropback']:
            for y in [2, 50, 98]:
                context = {'action': action, 'yardline_100': y}
                query = kernel.frame(context)
                joint, removed = clean_joint(kernel.model.predict_joint(query), query)
                prediction = forecast(baseline, joint, query.assign(event='advance', exact_yards=0))
                samples = kernel.sample(context, n=5000, seed=42)
                observed = np.array([s['ball_displacement'] for s in samples if s['event'] in CLEAN_EVENTS])
                if not np.all(np.isfinite(observed)) or not np.all(observed == np.rint(observed)):
                    raise ValueError('Reference sampler escaped finite integer support')
                counts = np.bincount(observed.astype(int) + 100, minlength=len(GRID))
                empirical_cdf = np.cumsum(counts / counts.sum())
                forecast_cdf = np.cumsum(prediction['pmf'][0])
                error = float(np.max(np.abs(empirical_cdf - forecast_cdf)))
                envelope = float(np.sqrt(np.log(2 * 6 / .01) / (2 * len(observed))))
                if error > envelope:
                    raise ValueError(f'Actual sampler disagrees with analytic law: {context}: {error}>{envelope}')
                checks.append({'context': context, 'draws': 5000, 'clean_draws': len(observed),
                               'max_cdf_error': error, 'dkw_union_99_percent_envelope': envelope,
                               'removed_penalty_probability': float(removed[0])})
                print('Reference verified', context, 'CDF error', error, 'bound', envelope, flush=True)
        provenance = {'version': 5, 'dataset_id': dataset['dataset_id'], 'laws_run_id': assessment['run_id'],
                      'laws_path': str(laws_path.relative_to(root)), 'laws_sha256': digest(laws_path),
                      'protocol_sha256': digest(folder / 'protocol.json'),
                      'training_seasons': fold['train'], 'calibration_seasons': fold['calibration'],
                      'selection': summary['promotion'], 'endpoint_origin': 'distribution artifact, not donor identity'}
        portfolio = ExactYardPortfolio(laws, summary['promotion'], assessment['support'], provenance)
        sample_checks = 0
        for kind in laws:
            portfolio.selected = kind
            for action in ['run', 'dropback']:
                for y in [1, 2, 50, 98, 99]:
                    context = {'action': action, 'yardline_100': y}
                    prediction = portfolio.predict(context)
                    assert np.isclose(prediction['pmf'].sum(), 1)
                    for s in portfolio.sample(context, n=100, seed=42):
                        yard = s['ball_displacement']
                        assert yard is not None and y - 100 <= yard <= y
                        if s['event'] == 'offense_touchdown':
                            assert yard == y and s['actor_points'] == 6
                        elif s['event'] in ['defense_touchdown', 'safety']:
                            assert yard == y - 100 and s['opponent_points'] > 0
                        elif s['event'] == 'incomplete':
                            assert yard == 0
                        else:
                            assert y - 100 < yard < y
                        assert s['source'] is None and s['yard_model_provenance']['laws_sha256'] == provenance['laws_sha256']
                        assert s['out_of_bounds'] is None and s['game_clock_seconds'] is None
                        if s['event'] in ['interception', 'fumble_lost']:
                            assert s['physical_possession'] == 'unresolved' and s['requires_rule_resolution']
                        sample_checks += 1
        portfolio.selected = summary['promotion']
        rejected = 0
        for context in [{'action': 'run', 'yardline_100': 50, 'event': 'advance'},
                        {'action': 'run', 'yardline_100': 50, 'down': 4},
                        {'action': 'run', 'yardline_100': 50, 'ydstogo': 1},
                        {'action': 'run', 'yardline_100': 50, 'seconds_remaining': 60},
                        {'action': 'punt', 'yardline_100': 50},
                        {'action': 'run', 'yardline_100': 50.5}]:
            try:
                portfolio.sample(context, seed=42)
            except ValueError:
                rejected += 1
            else:
                raise ValueError('Invalid input accepted')
        for law in laws.values():
            law.cache.clear()
        destination = run.path / 'portfolio.joblib'
        joblib.dump(portfolio, destination, compress=3)
        run.artifact(destination)
        code = ('import sys; from football_transition.predictive.artifacts import load_model; p=load_model(sys.argv[1]); '
                's=p.sample({"action":"run","yardline_100":50},n=10,seed=42); '
                'assert all(x["source"] is None and x["live_seconds"] is None for x in s); '
                'assert abs(p.predict({"action":"dropback","yardline_100":50})["pmf"].sum()-1)<1e-10')
        subprocess.run([sys.executable, '-c', code, str(destination)], check=True)
        verification = {'run_id': run.manifest['run_id'], 'reference_sampler': checks,
                        'sample_checks': sample_checks, 'invalid_input_rejections': rejected,
                        'fresh_process_load_verified': True, 'protected_files_verified': len(protocol['preserved']),
                        'monte_carlo_role': 'Reference check only; forecasts/scores use the analytic law.',
                        'point_mass_and_rule_geometry_tests': 'tests/test_exact_yards.py',
                        'law_bin_mass_checks': 'Every positive fixed event/bin cell has normalized conditional support.'}
        write_json(folder / 'verification.json', verification)
        write_json(run.path / 'verification.json', verification); run.artifact(run.path / 'verification.json')
        run.log_metrics(verification)
        write_json(folder / 'candidate.json', {**provenance, 'run_id': run.manifest['run_id'],
                                              'path': str(destination.relative_to(root)),
                                              'sha256': digest(destination), 'deployed': False,
                                              'training_seasons': fold['train'], 'scope': 'conditional endpoint research',
                                              'not_full_mdp': True, 'no_2025_rows': True})
    validate(root, protocol, dataset)


if __name__ == '__main__':
    main()
