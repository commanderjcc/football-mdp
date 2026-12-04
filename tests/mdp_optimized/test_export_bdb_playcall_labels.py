from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts/mdp_optimized"


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import export_bdb_playcall_labels

    return export_bdb_playcall_labels


def test_export_offense_pools_charted_rpo_and_unlocated_runs(exporter, monkeypatch, tmp_path):
    plays = pd.DataFrame({
        "game_id": ["2022_01_BUF_LA"] * 3,
        "playId": [1, 2, 3],
        "week": [1, 1, 1],
        "outcome": ["run", "run", "run"],
        "family": ["run", "run", "run"],
        "rushLocationType": ["INSIDE_LEFT", "OUTSIDE_RIGHT", None],
        "charted_screen": [False, False, False],
        "conditional": [False, True, False],
        "mean_depth": [np.nan, np.nan, np.nan],
        "skill_mean_depth": [np.nan, np.nan, np.nan],
        "run_direction": ["interior", "outside", None],
        "run_design": ["interior", "outside", None],
    })
    alternatives_path = str(REPO / "scripts/mdp_optimized/audit_offensive_action_alternatives.py")

    def fake_run_path(path: str, *args, **kwargs):
        if path == alternatives_path:
            return {
                "base": {"checked_inputs": lambda *a, **kw: {}},
                "prepare": lambda _paths: plays,
            }
        return run_path(path, *args, **kwargs)

    monkeypatch.setattr(exporter, "run_path", fake_run_path)

    exported = exporter.export_offense(REPO, tmp_path)
    assert exported["offensive_action"].tolist() == ["run", "run", "run"]
    assert exported["rpo_flag"].tolist() == [False, True, False]
    assert exported["offensive_evidence"].tolist() == [
        "charted_run_location", "charted_rpo", "missing_run_location",
    ]
    assert exported["run_direction"].iloc[:2].tolist() == ["interior", "outside"]
    assert pd.isna(exported["run_direction"].iloc[2])
