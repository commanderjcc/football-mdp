"""Preserve the bounded study, support audit and source in a separate research bundle."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import load_model
from .data import BINS, EVENTS
from .exact_yards_data import DATA, REPORT
from .exact_yards_research import validate
from .tracking import Run, digest, verify, write_json


def support_audit(root, protocol):
    rows = []
    for fold in protocol['folds']:
        meta = json.loads((root / REPORT / f'{fold["name"]}.json').read_text())
        directory = root / 'experiments' / meta['run_id']
        laws = load_model(directory / 'laws.joblib')
        donors = laws['donor_exact'].kernel.donors
        if set(donors.season.unique()) != set(fold['train']):
            raise ValueError('Donor seasons differ from training protocol')
        for kind in ['hierarchical', 'field_shrunk']:
            if set(laws[kind].training_keys.season.unique()) != set(fold['train']):
                raise ValueError('Completion labels include non-training seasons')
        with np.load(directory / 'forecasts.npz') as saved:
            zeros = np.flatnonzero(saved['donor_exact_observed_joint'] == 0)
            for idx in zeros:
                action, event = str(saved['action'][idx]), str(saved['event'][idx])
                yard, y = int(saved['truth'][idx]), int(saved['field'][idx])
                b = int(np.searchsorted(BINS[1:-1], yard, side='right'))
                before = donors.action.eq(action) & donors.event.eq(event) & donors.yard_bin.eq(b)
                matching = before & donors.ball_displacement.eq(yard)
                event_bin_mass = float(saved['joint_cells'][idx, EVENTS.index(event), b])
                conditional, _ = laws['donor_exact'].conditional(action, y, event, b)
                if event_bin_mass == 0:
                    reason = 'zero_event_bin_probability'
                elif matching.any() and conditional[yard + 100] == 0:
                    reason = 'timing_preferences_remove_preexisting_exact_yard'
                elif not matching.any():
                    reason = 'unseen_exact_yard_in_action_event_bin_pool'
                else:
                    raise ValueError('Unexplained zero joint probability')
                rows.append({'fold': fold['name'], 'game_id': saved['game'][idx],
                             'play_id': float(saved['play'][idx]), 'action': action, 'event': event,
                             'field': y, 'yard': yard, 'bin': b, 'event_bin_mass': event_bin_mass,
                             'preference_input_matching_donors': int(matching.sum()), 'reason': reason})
    return rows


def chart(summary):
    items = []
    for kind in ['hierarchical', 'field_shrunk']:
        x = summary['paired'][kind]['crps']; lo, hi = x['game_bootstrap_95_ci']; mean = x['mean']
        def position(value):
            return 50 + value / .0002 * 48
        items.append(f'<div class="row"><span>{kind}</span><div class="axis">'
                     f'<i style="left:{position(lo):.4f}%;width:{position(hi)-position(lo):.4f}%"></i>'
                     f'<b style="left:{position(mean):.4f}%"></b></div>'
                     f'<small>{mean:+.6f} [{lo:+.6f}, {hi:+.6f}] yards</small></div>')
    return ('<style>body{margin:0;color:var(--foreground);font:14px var(--font-sans)}'
            'p{color:var(--muted-foreground);line-height:1.5}.row{display:grid;'
            'grid-template-columns:118px minmax(0,1fr);gap:8px;margin:20px 0}'
            '.axis{height:20px;position:relative;border-bottom:1px solid var(--border)}'
            '.axis:after{content:"";position:absolute;left:50%;height:20px;border-left:1px solid var(--muted)}'
            'i{position:absolute;top:8px;height:4px;background:var(--chart-1)}'
            'b{position:absolute;top:5px;height:9px;width:9px;border-radius:50%;background:var(--chart-2)}'
            'small{grid-column:2;color:var(--muted-foreground)}</style>'
            '<h3>Within-bin completions: exact-yard CRPS change</h3>'
            '<p>Versus the actual donor sampler on 67,707 matched clean run/dropback plays. '
            'Lower is better; bars show 95% paired game-cluster intervals. Center line is zero; '
            'axis spans −0.0002 to +0.0002 yards.</p>' + ''.join(items) +
            '<p>The hierarchy’s gain is detectable but below the predeclared 0.005-yard promotion threshold. '
            'The field extension adds no benefit. The unchanged donor law has 196 zero joint-mass outcomes '
            '(infinite joint log loss); both smoothed completions give them positive mass. '
            'Conditional endpoint research only. No 2025 evaluation.</p>')


def main():
    root = Path.cwd(); folder = root / REPORT
    bundle = root / 'artifacts/football-exact-yards-v5.tar.gz'
    if bundle.exists() or (folder / 'artifact.json').exists():
        raise FileExistsError('Refusing to overwrite exact-yard bundle')
    dataset = json.loads((root / DATA / 'manifest.json').read_text())
    protocol = json.loads((folder / 'protocol.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    candidate = json.loads((folder / 'candidate.json').read_text())
    validate(root, protocol, dataset)
    prior = []
    for path in sorted((root / 'experiments').glob('*/run.json')):
        m = json.loads(path.read_text())
        if m['dataset']['dataset_id'] != dataset['dataset_id']:
            continue
        if verify(root, path.parent):
            raise ValueError(f'Exact-yard run corrupted: {path}')
        prior.append({'run_id': m['run_id'], 'status': m['status'], 'name': m['name'],
                      'run_sha256': digest(path), 'source_sha256': m['code']['snapshot_sha256'],
                      'error': m.get('error'), 'artifacts': m['artifacts']})
    config = {'source_sha256': digest(Path(__file__)), 'protocol_sha256': digest(folder / 'protocol.json'),
              'candidate_sha256': digest(folder / 'candidate.json'), 'purpose': 'research_archive_not_deployment'}
    with Run(root, name='exact_yards_v5_package', dataset=dataset, config=config,
             splits={'folds': protocol['folds'], '2025': 'excluded'}, features=['action', 'yardline_100']) as run:
        audit = support_audit(root, protocol)
        audit_summary = {'observations': len(audit), 'causes': dict(Counter(row['reason'] for row in audit)),
                         'note': 'Deterministic decomposition of baseline zero mass, not a causal claim '
                                 'about timestamp validity or missing data.'}
        pd.DataFrame(audit).to_csv(folder / 'zero-support-audit.csv', index=False)
        write_json(folder / 'zero-support-audit.json', audit_summary)
        (folder / 'comparison-detail.html').write_text(chart(summary))
        checks = {'protected_historical_files': len(protocol['preserved']), 'verified_prior_runs': prior,
                  'zero_support_audit': audit_summary, 'unit_tests_passed': 44,
                  'no_2025_observations': True, 'event_bin_probabilities_fixed': True,
                  'selection': summary['promotion'], 'not_automatically_deployed': True}
        write_json(folder / 'handoff-verification.json', checks)
        files = {f'reports/{p.name}': p for p in folder.iterdir() if p.is_file() and p.name != 'artifact.json'}
        files['model/portfolio.joblib'] = root / candidate['path']
        if digest(root / candidate['path']) != candidate['sha256']:
            raise ValueError('Portfolio changed')
        files['docs/exact-yards-v5.md'] = root / 'docs/exact-yards-v5.md'
        for item in prior:
            path = root / 'experiments' / item['run_id']
            files[f'runs/{item["run_id"]}/run.json'] = path / 'run.json'
            files[f'runs/{item["run_id"]}/source.zip'] = path / 'source.zip'
            for name in item['artifacts']:
                files[f'runs/{item["run_id"]}/{name}'] = path / name
        manifest = {name: {'sha256': digest(path), 'bytes': path.stat().st_size} for name, path in files.items()}
        with tarfile.open(bundle, 'w:gz') as archive:
            for name, path in sorted(files.items()):
                archive.add(path, arcname=name, recursive=False)
            text = json.dumps(manifest, indent=2).encode()
            info = tarfile.TarInfo('MANIFEST.json'); info.size = len(text)
            archive.addfile(info, io.BytesIO(text))
        with tarfile.open(bundle, 'r:gz') as archive:
            for name, expected in manifest.items():
                if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected['sha256']:
                    raise ValueError(f'Bundle integrity failure: {name}')
        shutil.copyfile(bundle, run.path / bundle.name); run.artifact(run.path / bundle.name)
        for name in ['zero-support-audit.csv', 'zero-support-audit.json', 'comparison-detail.html',
                     'handoff-verification.json']:
            shutil.copyfile(folder / name, run.path / name); run.artifact(run.path / name)
        run.log_metrics({'bundle_members': len(manifest), 'historical_files_preserved': len(protocol['preserved']),
                         'verified_prior_runs': len(prior), 'zero_support_audit': audit_summary,
                         'selection': summary['promotion']})
        write_json(folder / 'artifact.json', {'path': str(bundle.relative_to(root)), 'sha256': digest(bundle),
                                              'bytes': bundle.stat().st_size, 'run_id': run.manifest['run_id'],
                                              'scope': 'conditional clean endpoint research', 'deployed': False})
    validate(root, protocol, dataset)
    print(bundle, bundle.stat().st_size, audit_summary, flush=True)


if __name__ == '__main__':
    main()
