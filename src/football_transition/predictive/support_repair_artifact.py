"""Separately package a gate-qualified repair; preserve every historical kernel."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .artifacts import load_model
from .exact_yards import GRID, clean_joint, forecast
from .support_repair import FIXED_ALPHA, RepairedEndpointPortfolio, RepairLaw, mix_predictions
from .support_repair_research import DATA, REPORT, validate
from .tracking import Run, digest, verify, write_json


def main():
    root = Path.cwd(); folder = root / REPORT
    if (folder / 'candidate.json').exists():
        raise FileExistsError('Refusing to overwrite repaired research candidate')
    protocol = json.loads((folder / 'protocol.json').read_text())
    dataset = json.loads((root / DATA / 'manifest.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    validate(root, protocol, dataset)
    selected = summary['selected']
    if selected is None:
        print('No repaired candidate passed the declared gates; report only.', flush=True)
        return
    fold = protocol['folds'][-1]
    meta = json.loads((folder / f'{fold["name"]}.json').read_text())
    path = root / 'experiments' / meta['parent_laws_run'] / 'laws.joblib'
    if verify(root, path.parent):
        raise ValueError('Parent law integrity failure')
    laws = load_model(path)
    alpha = meta['alpha'] if selected == 'calibrated_repair' else FIXED_ALPHA
    laws = {'donor_exact': laws['donor_exact'], 'hierarchical': laws['hierarchical']}
    laws['support_repair'] = RepairLaw(laws['donor_exact'], laws['hierarchical'], alpha)
    cfg = {'protocol_sha256': digest(folder / 'protocol.json'), 'source_sha256': digest(Path(__file__)),
           'selected': selected, 'alpha': alpha, 'parent_laws_sha256': digest(path),
           'fold_run': meta['run_id'], 'seed': 42}
    with Run(root, name='support_repair_v6_candidate_verification', dataset=dataset, config=cfg,
             splits=fold, features=laws['donor_exact'].kernel.model.features) as run:
        provenance = {'version': 6, 'dataset_id': dataset['dataset_id'], 'selected': selected, 'alpha': alpha,
                      'parent_laws_path': str(path.relative_to(root)), 'parent_laws_sha256': digest(path),
                      'calibration_run': meta['run_id'], 'calibration_seasons': fold['calibration'],
                      'training_seasons': fold['train'], 'protocol_sha256': cfg['protocol_sha256'],
                      'endpoint_source': 'trained positive mixture; no historical donor identity'}
        portfolio = RepairedEndpointPortfolio(laws, 'support_repair', meta['support'], provenance)
        # Direct conditional-law forecasts must reproduce the stored linear mixture.
        frame = pd.read_parquet(root / 'data/processed/exact-yards-v5/cohort.parquet')
        for f in protocol['folds']:
            m = json.loads((folder / f'{f["name"]}.json').read_text())
            parent = root / 'experiments' / m['parent_laws_run'] / 'laws.joblib'
            ll = load_model(parent)
            aa = m['alpha'] if selected == 'calibrated_repair' else FIXED_ALPHA
            law = RepairLaw(ll['donor_exact'], ll['hierarchical'], aa)
            q = frame.loc[frame.eligible & frame.season.isin(f['assessment'])].iloc[::700].reset_index(drop=True)
            joint, _ = clean_joint(ll['donor_exact'].kernel.model.predict_joint(q), q)
            actual = forecast(law, joint, q)
            expected = mix_predictions(forecast(ll['donor_exact'], joint, q),
                                       forecast(ll['hierarchical'], joint, q), aa)
            for key in actual:
                np.testing.assert_allclose(actual[key], expected[key], atol=2e-15)
        checks = []; sample_count = 0
        for action in ['run', 'dropback']:
            for y in [2, 50, 98]:
                context = {'action': action, 'yardline_100': y}
                prediction = portfolio.predict(context)
                samples = portfolio.sample(context, n=5000, seed=42)
                values = []
                for s in samples:
                    yard = s['ball_displacement']; values.append(yard)
                    assert yard is not None and y - 100 <= yard <= y
                    if s['event'] == 'offense_touchdown':
                        assert yard == y and s['actor_points'] == 6
                    elif s['event'] in ['defense_touchdown', 'safety']:
                        assert yard == y - 100 and s['opponent_points'] > 0
                    elif s['event'] == 'incomplete':
                        assert yard == 0
                    else:
                        assert y - 100 < yard < y
                    assert s['source'] is None and s['yard_model_provenance']['alpha'] == alpha
                    assert all(s[key] is None for key in ['out_of_bounds', 'live_seconds', 'game_clock_seconds',
                                                        'elapsed_live_seconds', 'between_play_runoff'])
                    assert s['requires_joint_marks_resolution']
                    if s['event'] in ['interception', 'fumble_lost']:
                        assert s['physical_possession'] == 'unresolved' and s['requires_rule_resolution']
                    sample_count += 1
                empirical = np.bincount(np.asarray(values, dtype=int) + 100, minlength=len(GRID)) / len(samples)
                error = float(np.max(np.abs(np.cumsum(empirical) - np.cumsum(prediction['pmf']))))
                bound = float(np.sqrt(np.log(2 * 6 / .01) / (2 * len(samples))))
                if error > bound:
                    raise ValueError('Repair sampler disagrees with analytic marginal')
                checks.append({'context': context, 'draws': len(samples), 'max_cdf_error': error,
                               'simultaneous_99_percent_dkw_bound': bound})
                print('Repair sampler checked', context, error, bound, flush=True)
        rejected = 0
        for context in [{'action': 'run', 'yardline_100': 50, 'event': 'advance'},
                        {'action': 'run', 'yardline_100': 50, 'down': 4},
                        {'action': 'run', 'yardline_100': 50, 'ydstogo': 1},
                        {'action': 'run', 'yardline_100': 50, 'game_seconds_remaining': 60},
                        {'action': 'punt', 'yardline_100': 50}, {'action': 'run', 'yardline_100': 50.5}]:
            try:
                portfolio.sample(context, seed=42)
            except ValueError:
                rejected += 1
            else:
                raise ValueError('Forbidden input accepted')
        for law in laws.values():
            law.cache.clear()
        destination = run.path / 'repaired-endpoint-portfolio.joblib'
        joblib.dump(portfolio, destination, compress=3); run.artifact(destination)
        code = ('import sys; from football_transition.predictive.artifacts import load_model; p=load_model(sys.argv[1]); '
                's=p.sample({"action":"run","yardline_100":50},n=30,seed=42); '
                'assert all(x["source"] is None and x["requires_joint_marks_resolution"] for x in s); '
                'assert abs(p.predict({"action":"dropback","yardline_100":50})["pmf"].sum()-1)<1e-10')
        subprocess.run([sys.executable, '-c', code, str(destination)], check=True)
        result = {'run_id': run.manifest['run_id'], 'samples': sample_count, 'sampler_checks': checks,
                  'fresh_process_load_verified': True, 'rejected_input_checks': rejected,
                  'conditional_mixture_forecast_replay': True, 'historical_files_verified': len(protocol['preserved'])}
        write_json(folder / 'candidate-verification.json', result)
        write_json(run.path / 'verification.json', result); run.artifact(run.path / 'verification.json')
        run.log_metrics(result)
        write_json(folder / 'candidate.json', {**provenance, 'run_id': run.manifest['run_id'],
                                              'path': str(destination.relative_to(root)), 'sha256': digest(destination),
                                              'deployed': False, 'separately_named_support_repair': True,
                                              'scope': 'clean observed run/dropback endpoint only',
                                              'assessment_seasons': fold['assessment'], 'no_2025_observations': True})
    validate(root, protocol, dataset)


if __name__ == '__main__':
    main()
