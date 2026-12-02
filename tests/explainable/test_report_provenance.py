import json
from pathlib import Path

import pytest

from football_transition.explainable.report_provenance import BENCHMARK_AUDIT, ReportReferences
from football_transition.explainable.tracking import digest


def test_report_provenance_reads_archived_runs_and_checks_integrated_report(tmp_path):
    root = tmp_path / "integrated"
    workspace = tmp_path / "original"
    raw = workspace / "data/raw/source.parquet"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"original input bytes")
    audit = workspace / "experiments" / BENCHMARK_AUDIT
    deployment = workspace / "experiments/deployment"
    report_path = root / "docs/explainable/model_report.md"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("Original report")
    # A colliding run ID in the integrated store cannot satisfy an archive lookup.
    collision = root / "experiments/explainable" / BENCHMARK_AUDIT
    collision.mkdir(parents=True)
    (collision / "run.json").write_text("{}")
    for run, name, data in (
        (audit, report_path.name, report_path.read_bytes()),
        (deployment, "model.joblib", b"original model bytes"),
    ):
        run.mkdir(parents=True)
        (run / "source.zip").write_bytes(b"source snapshot")
        (run / name).write_bytes(data)
        (run / "run.json").write_text(json.dumps({
            "dataset": {"files": [{"path": "data/raw/source.parquet", "sha256": digest(raw)}]},
            "code": {"snapshot_sha256": digest(run / "source.zip")},
            "artifacts": {name: {"sha256": digest(run / name)}},
        }))
    (workspace / "experiments/summary.json").write_text('{"holdout_run_id":"deployment"}')

    references = ReportReferences(root, workspace)
    assert references.verified_deployment() == deployment
    assert references.verify_reports(BENCHMARK_AUDIT, (report_path.name,)) == {
        "docs/explainable/model_report.md": digest(report_path),
    }
    report_path.write_text("Edited report")
    with pytest.raises(ValueError, match="Protected report changed"):
        references.verify_reports(BENCHMARK_AUDIT, (report_path.name,))
    raw.write_bytes(b"changed input bytes")
    with pytest.raises(ValueError, match="Artifact integrity failure"):
        references.verified_deployment()


def test_preserved_markdown_matches_original_artifact_index():
    docs = Path(__file__).resolve().parents[2] / "docs/explainable"
    index = json.loads((docs / "artifact_index.json").read_text())
    hashes = {
        Path(path).name: artifact["sha256"]
        for run in index["runs"].values()
        for path, artifact in run["artifacts"].items()
        if path.endswith(".md")
    }
    assert hashes.keys() == {path.name for path in docs.glob("*_report.md")}
    assert {name: digest(docs / name) for name in hashes} == hashes
