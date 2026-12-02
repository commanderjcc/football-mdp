import json
from pathlib import Path

import pytest

from football_transition.predictive import (
    exact_yards_research,
    support_repair_research,
    timing_v4_research,
)
from football_transition.predictive.archive_identity import implementation_digest
from football_transition.predictive.chronology_research import dependencies
from football_transition.predictive.train import cache_implementation_matches

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("research", [exact_yards_research, support_repair_research, timing_v4_research])
def test_relocated_implementation_matches_frozen_protocol(research):
    protocol = json.loads((ROOT / research.REPORT / "protocol.json").read_text())
    assert research.implementation() == protocol["implementation"]


def test_unrelated_replay_edit_invalidates_frozen_implementation(tmp_path):
    source = Path(support_repair_research.__file__)
    modified = tmp_path / source.name
    modified.write_bytes(source.read_bytes() + b"\n# unrelated change\n")
    assert implementation_digest(modified) != implementation_digest(source)


def test_chronology_and_legacy_training_cache_keep_original_model_identity():
    protocol = json.loads((ROOT / "reports/chronology-v3/protocol.json").read_text())
    migration = json.loads((ROOT / "reports/cache-compatibility.json").read_text())
    assert dependencies() == protocol["dependencies"]
    assert dependencies()["models.py"] == migration["current_models_sha256"]
    for name in ("models.py", "predictive/models.py"):
        for sha in [migration["current_models_sha256"], *migration["compatible_models_sha256"]]:
            manifest = {"code": {"files": [{"path": f"src/football_transition/{name}", "sha256": sha}]}}
            assert cache_implementation_matches(ROOT, manifest, migration["dataset_id"])
