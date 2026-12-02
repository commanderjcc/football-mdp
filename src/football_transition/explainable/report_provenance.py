"""Resolve protected report inputs in the workspace that registered them."""
from __future__ import annotations

import json
from pathlib import Path

from .tracking import digest, verify

BENCHMARK_AUDIT = "20261129T031158-9bebaf7a4d"
BENCHMARK_REPORTS = ("model_report.md", "benchmark.json")


class ReportReferences:
    def __init__(self, root: Path, legacy_root: Path | None) -> None:
        self.root = root.resolve()
        self.workspace = legacy_root.resolve() if legacy_root is not None else self.root
        self.experiments = self.workspace / ("experiments" if legacy_root is not None else
                                             "experiments/explainable")
        self.data = self.workspace / ("data" if legacy_root is not None else "data/explainable")

    def verified_run(self, run_id: str) -> Path:
        path = self.experiments / run_id
        errors = verify(self.workspace, path)
        if errors:
            raise ValueError(f"Artifact integrity failure: {errors}")
        return path

    def verify_reports(self, run_id: str, names: tuple[str, ...]) -> dict[str, str]:
        path = self.verified_run(run_id)
        artifacts = json.loads((path / "run.json").read_text())["artifacts"]
        hashes = {}
        for name in names:
            target = self.root / "docs/explainable" / name
            expected = artifacts[name]["sha256"]
            if not target.is_file() or digest(target) != expected:
                raise ValueError(f"Protected report changed: {target}")
            hashes[str(target.relative_to(self.root))] = expected
        return hashes

    def verified_deployment(self) -> Path:
        summary = json.loads((self.experiments / "summary.json").read_text())
        return self.verified_run(summary["holdout_run_id"])
