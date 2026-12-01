"""Bundle trusted local kernels, source snapshots, provenance and reports for handoff."""
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = {}
    for label, metadata_name in [('evaluated', 'evaluated_model.json'), ('deployment', 'deployment.json')]:
        metadata_path = ROOT / 'reports' / metadata_name
        if not metadata_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text())
        model_path = ROOT / metadata['kernel_path']
        files[f'model/{label}-kernel.joblib'] = model_path
        run_path = ROOT / 'experiments' / metadata['run_id']
        for name in ['run.json', 'source.zip']:
            files[f'runs/{label}/{name}'] = run_path / name
    if not files:
        raise SystemExit('No evaluated or deployment model exists')
    for name in ['selection.json', 'test.json', 'results.md', 'dataset-manifest.json', 'data-audit.json',
                 'evaluated_model.json', 'deployment.json', 'timing-audit.json', 'sampler-verification.json']:
        path = ROOT / 'reports' / name
        if path.exists():
            files[f'reports/{name}'] = path
    files['docs/model.md'] = ROOT / 'docs/model.md'
    manifest = {name: {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'bytes': p.stat().st_size}
                for name, p in files.items()}
    destination = ROOT / 'artifacts/football-transition-v1.tar.gz'
    destination.parent.mkdir(exist_ok=True)
    readme = ("Extract runs/deployment/source.zip (or evaluated/source.zip) into a source directory, "
              "run uv sync --locked there, and load model/deployment-kernel.joblib with joblib. "
              "These are trusted local Python artifacts. Evaluated weights train through2024; "
              "deployment weights include2025 and have no independent test. "
              "reports/dataset-manifest.json identifies all original data bytes. "
              "Raw data is preserved separately under data/objects in the original workspace.\n")
    with tarfile.open(destination, 'w:gz') as archive:
        for name, path in files.items():
            archive.add(path, arcname=name, recursive=False)
        for name, value in [('MANIFEST.json', json.dumps(manifest, indent=2)), ('README.txt', readme)]:
            payload = value.encode()
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    print(destination)


if __name__ == '__main__':
    main()
