import json
import subprocess
import zipfile

import pytest

from football_transition.predictive.tracking import Run, comparable, register_dataset, verify


@pytest.fixture
def project(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("experiments/\ndata/\n")
    (tmp_path / "train.py").write_text("original")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=Test", "-c",
                    "user.email=test@local.invalid", "commit", "-qm", "fixture"], check=True)
    (tmp_path / "data").mkdir()
    data = tmp_path / "data" / "input.csv"
    data.write_text("yards\n3\n")
    dataset = register_dataset(tmp_path, [data], sources=[{"url": "https://example.org/data"}],
                               recipe={"version": 1}, destination=tmp_path / "data" / "manifest.json")
    return tmp_path, dataset


def test_snapshot_and_integrity(project):
    root, dataset = project
    (root / "train.py").write_text("uncommitted")
    (root / "new.py").write_text("untracked")
    (root / ".env").write_text("secret")
    with Run(root, name="baseline", dataset=dataset, config={"seed": 5},
             splits={"test": [2025]}, features=["yardline_100"]) as run:
        run.log_metrics({"validation_nll": 2.3})
        model = run.path / "model.bin"
        model.write_bytes(b"model")
        run.artifact(model)
        with pytest.raises(ValueError):
            run.artifact(root / "train.py")
    with zipfile.ZipFile(run.path / "source.zip") as archive:
        assert archive.read("train.py") == b"uncommitted"
        assert archive.read("new.py") == b"untracked"
        assert ".env" not in archive.namelist()
    assert verify(root, run.path) == []
    model.write_bytes(b"changed")
    assert verify(root, run.path) == [str(model)]
    assert json.loads((run.path / "run.json").read_text())["status"] == "completed"


def test_failure_and_data_tampering(project):
    root, dataset = project
    with (pytest.raises(RuntimeError),
          Run(root, name="failure", dataset=dataset, config={}, splits={}, features=[]) as run):
        raise RuntimeError("training failed")
    assert run.manifest["status"] == "failed"
    (root / "data" / "input.csv").write_text("different")
    assert verify(root, run.path) == [str(root / "data" / "input.csv")]


def test_identity_and_comparison(project):
    root, dataset = project
    again = register_dataset(root, [root / "data" / "input.csv"], sources=[], recipe={"version": 1},
                             destination=root / "data" / "manifest2.json")
    assert again["dataset_id"] == dataset["dataset_id"]
    assert comparable([{"dataset": dataset, "splits": {"val": 2024}},
                       {"dataset": again, "splits": {"val": 2024}}])
    assert not comparable([{"dataset": dataset, "splits": {"val": 2024}},
                           {"dataset": again, "splits": {"val": 2025}}])


def test_dataset_snapshot_survives_source_overwrite(project):
    root, dataset = project
    source = root / dataset['files'][0]['path']
    preserved = root / dataset['files'][0]['snapshot']
    original = source.read_bytes()
    source.write_bytes(b'new dataset version')
    assert preserved.read_bytes() == original
    new = register_dataset(root, [source], sources=[], recipe={'version': 1},
                           destination=root / 'data/manifest-new.json')
    assert new['dataset_id'] != dataset['dataset_id']
    assert preserved.read_bytes() == original
