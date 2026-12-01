"""Cross-family integration: artifact decoding, store isolation, and entry points."""
import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

from football_transition import models as predictive_models
from football_transition.explainable import models as explainable_models
from football_transition.explainable.artifacts import load_model
from football_transition.explainable.kernel import TransitionKernel
from football_transition.predictive import Kernel


@pytest.mark.parametrize("compression", [0, 3])
def test_original_explainable_class_path_loads_without_predictive_module_mutation(tmp_path, compression):
    # Produce a real legacy joblib in a fresh interpreter with the old package name.
    # Synthetic class state tests remapping without fitting another research model.
    script = '''
import sys, types, joblib, numpy as np
package=types.ModuleType('football_transition'); package.__path__=[]
module=types.ModuleType('football_transition.models')
sys.modules['football_transition']=package
sys.modules['football_transition.models']=module
exec('class DistributionModel: pass', module.__dict__)
model=module.DistributionModel(); model.fixture=np.arange(12).reshape(3,4)
joblib.dump(model, sys.argv[1], compress=int(sys.argv[2]))
'''
    artifact = tmp_path / "legacy.joblib"
    subprocess.run([sys.executable, "-c", script, str(artifact), str(compression)], check=True)
    before = sys.modules["football_transition.models"]
    restored = load_model(artifact)
    assert isinstance(restored, explainable_models.DistributionModel)
    np.testing.assert_array_equal(restored.fixture, np.arange(12).reshape(3, 4))
    assert sys.modules["football_transition.models"] is before is predictive_models
    assert Kernel.__module__ == "football_transition.sampling"


def test_current_explainable_and_predictive_artifacts_coexist(tmp_path):
    path = tmp_path / "new.joblib"
    joblib.dump(explainable_models.DistributionModel("prior", {}), path)
    assert isinstance(load_model(path), explainable_models.DistributionModel)
    predictive = predictive_models.Empirical(["action", "yardline_100"])
    joblib.dump(predictive, path)
    assert isinstance(joblib.load(path), predictive_models.Empirical)
    with pytest.raises((AttributeError, ValueError)):
        load_model(path)


def test_both_trackers_ignore_other_family_runs(tmp_path):
    for store, name in [("experiments", "predictive"), ("experiments/explainable", "explainable")]:
        run = tmp_path / store / name
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"run_id": name, "name": name,
                                                   "status": "completed", "metrics": {}}))
    for family in ["predictive", "explainable"]:
        command = Path(sys.executable).parent / f"football-{family}-exp"
        output = subprocess.check_output([str(command), "list", "--root", str(tmp_path)], text=True)
        assert output.split()[:2] == [family, family]
        assert len(output.splitlines()) == 1


def test_kernel_loader_verifies_before_deserializing(tmp_path):
    run = tmp_path / "experiments/explainable/bad"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({
        "dataset": {"files": []}, "code": {"snapshot_sha256": "wrong"}, "artifacts": {},
    }))
    with pytest.raises(ValueError, match="Artifact integrity failure"):
        TransitionKernel.load(tmp_path, "bad")


@pytest.mark.parametrize("family", ["explainable", "predictive"])
@pytest.mark.parametrize("command", ["data", "train", "sample", "exp"])
def test_family_command_help_is_available_without_data(family, command, tmp_path):
    executable = Path(sys.executable).parent / f"football-{family}-{command}"
    subprocess.run([str(executable), "--help"], cwd=tmp_path, check=True,
                   stdout=subprocess.DEVNULL, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert not list(tmp_path.iterdir())
