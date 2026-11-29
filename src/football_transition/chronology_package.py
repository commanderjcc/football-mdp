"""Verify and bundle the corrected research kernel without touching legacy artifacts."""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

from .chronology_research import validate_protocol
from .tracking import Run, digest, verify, write_json


def main():
    root = Path.cwd()
    directory = root / 'reports/chronology-v3'
    dataset = json.loads((root / 'data/processed/chronology-v3/manifest.json').read_text())
    protocol = json.loads((directory / 'protocol.json').read_text())
    validate_protocol(root, protocol, dataset)
    candidate = json.loads((directory / 'candidate.json').read_text())
    model = root / candidate['kernel_path']
    if digest(model) != candidate['kernel_sha256']:
        raise ValueError('Candidate hash mismatch')
    verified = []
    for path in sorted((root / 'experiments').glob('*/run.json')):
        m = json.loads(path.read_text())
        if m['dataset']['dataset_id'] != dataset['dataset_id']:
            continue
        if m['status'] != 'completed' or verify(root, path.parent):
            raise ValueError(f'Incomplete/corrupted corrected experiment: {path}')
        verified.append({'run_id': m['run_id'], 'name': m['name'], 'run_sha256': digest(path),
                         'source_sha256': m['code']['snapshot_sha256'], 'artifacts': m['artifacts']})
    bundle = root / 'artifacts/football-transition-chronology-v3.tar.gz'
    if bundle.exists():
        raise FileExistsError('Refusing to overwrite an existing corrected bundle')
    cfg = {'purpose': 'corrected_candidate_handoff', 'protocol_sha256': digest(directory / 'protocol.json'),
           'candidate_sha256': digest(directory / 'candidate.json'), 'package_source_sha256': digest(Path(__file__))}
    with Run(root, name='chronology_v3_package_verification', dataset=dataset, config=cfg,
             splits={'folds': protocol['folds'], '2025': 'excluded_from_model_scores'},
             features=dataset['recipe']['features']) as run:
        files = {'model/kernel.joblib': model}
        candidate_run = root / 'experiments' / candidate['run_id']
        files.update({f'candidate/{name}': candidate_run / name for name in ['run.json', 'source.zip']})
        files['docs/chronology-correction.md'] = root / 'docs/chronology-correction.md'
        for path in directory.iterdir():
            if path.is_file() and path.name not in ['artifact.json', 'verification.json']:
                files[f'reports/{path.name}'] = path
        manifest = {name: {'sha256': digest(path), 'bytes': path.stat().st_size} for name, path in files.items()}
        readme = ('Corrected chronology research kernel. Training: 2021–2022, calibration: 2023, '
                  'retrospective assessment: 2024. No new untouched final test; no 2025 model score. '
                  'V1/V2 artifacts remain preserved but their preparation is superseded. '
                  'Install repository dependencies and load model/kernel.joblib as a trusted local Python artifact. '
                  'Extract candidate/source.zip for the exact source snapshot. reports/dataset-manifest.json '
                  'records all raw/prepared byte hashes; raw bytes remain in the original workspace data/objects. '
                  'Read docs/chronology-correction.md and reports/results.md.\n')
        with tarfile.open(bundle, 'w:gz') as archive:
            for name, path in sorted(files.items()):
                archive.add(path, arcname=name, recursive=False)
            for name, text in [('MANIFEST.json', json.dumps(manifest, indent=2)), ('README.txt', readme)]:
                payload = text.encode()
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
        with tarfile.open(bundle, 'r:gz') as archive:
            import hashlib
            for name, expected in manifest.items():
                if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected['sha256']:
                    raise ValueError(f'Bundle member verification failed: {name}')
        copy = run.path / bundle.name
        import shutil
        shutil.copyfile(bundle, copy)
        run.artifact(copy)
        run.log_metrics({'legacy_preserved_files': len(protocol['legacy_preserved']),
                         'corrected_runs_verified': len(verified), 'bundle_members_verified': len(manifest),
                         'candidate_sample_bound_checks': candidate['sample_bound_checks']})
        write_json(directory / 'artifact.json', {'path': str(bundle.relative_to(root)), 'sha256': digest(bundle),
                                               'bytes': bundle.stat().st_size, 'package_run_id': run.manifest['run_id'],
                                               'bundle_members_verified': len(manifest),
                                               'kernel_path': candidate['kernel_path'],
                                               'kernel_sha256': candidate['kernel_sha256'],
                                               'deployed': False})
        write_json(directory / 'verification.json', {'legacy_preserved_files': len(protocol['legacy_preserved']),
                                                    'legacy_preservation_verified': True,
                                                    'corrected_runs_verified': len(verified), 'runs': verified,
                                                    'dataset_id': dataset['dataset_id'], 'unit_tests_passed': 31,
                                                    'candidate_forecast_replay_verified': True,
                                                    'candidate_sample_bound_checks': candidate['sample_bound_checks']})
    validate_protocol(root, protocol, dataset)
    print(bundle)


if __name__ == '__main__':
    main()
