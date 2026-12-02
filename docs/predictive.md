<img src="../assets/icon.svg" width="64" height="64" alt="">

# test-football-model

**Chronology correction:** the original v1/v2 transition labels are superseded.
See [the correction guide](chronology-correction.md) and
[corrected results](../reports/chronology-v3/results.md). Original artifacts remain
preserved; the instructions for the original study below require its archived
source. Live preparation writes a separately registered corrected dataset.

See also [the separate timing-feasibility study](timing-v4.md): it validates
conditional clock-stop observations, not full live duration or controller runoff.

The [exact-yard completion study](exact-yards-v5.md) evaluates the actual
sampler distribution and documents support holes and bounded smoothing results.

The [separate support-repair study](support-repair-v6.md) qualifies a calibrated
positive mixture for exact endpoints while preserving v5's original decision.

## Goal

Learn the physical transition distribution for an NFL game MDP: ball movement,
scoring, turnovers, and play timing given the chosen action, field position, and
available physical context. A separate controller chooses plays, timeouts, kicks,
and other tactics; a rules layer applies down, line-to-gain and clock policy.
Down, yards-to-go, score, remaining time and other tactical state are excluded
from learned predictors.

The long-term action space includes broad offensive concepts and defensive calls.
The current public-data kernel supports ten action families including special
teams; it does not infer commanded deep passes or defensive coverage from
post-snap observations. The model contract documents unsupported and ambiguous
transitions explicitly.

## Requirements

- Predict joint physical outcome distributions conditioned on the chosen action
  and physically relevant pre-snap state; support finer play calls when suitable
  public labels exist.
- Account for every kind of snap, including offensive plays, kicks, and other special-teams plays.
- Use NFL play-by-play and participation data while preserving the source records for inspection.
- Document data sources, coverage, and limitations, and provide a repeatable way to obtain the data.

See the [dataset guide](data.md) for sources and download instructions.

## Experiment tracking

Install with `uv sync --locked`. The tracker has no runtime dependencies or server.

```python
from pathlib import Path
from football_transition.predictive.tracking import Run, register_dataset

root = Path.cwd()
dataset = register_dataset(
    root, [root / "data/plays.parquet"],
    sources=[{"url": "https://example.org/plays.parquet", "retrieved_at": "...",
              "attribution": "...", "license": "..."}],
    recipe={"version": 1, "filters": "..."},
    destination=root / "data/manifest.json",
)
with Run(root, name="baseline", dataset=dataset, config={"seed": 42},
         splits={"train": [2022, 2023], "validation": [2024], "test": [2025]},
         features=["action", "yardline_100"]) as run:
    # Fit a model and write its files inside run.path.
    run.log_metrics({"validation_nll": 2.3})
    # run.artifact(run.path / "model.bin")
```

Each `experiments/<run-id>/run.json` records exact dataset hashes, source provenance,
configuration, features, split protocol, package versions, timestamps, metrics,
status, and registered artifact hashes. Dataset bytes are retained under
`data/objects/<sha256>` so overwriting a working file preserves earlier versions.
`source.zip` preserves the actual source
bytes, including dirty and untracked files; the Git commit alone is insufficient.
Secrets in `.env*`, data, experiments, symlinks, and ignored files are excluded from
snapshots. Follow normal secret hygiene for source and configuration.

```sh
uv run football-predictive-exp list
uv run football-predictive-exp show RUN_ID
uv run football-predictive-exp compare --metric validation_nll
uv run football-predictive-exp verify RUN_ID
uv run pytest
uv run ruff check .
```

`compare` requires identical dataset identities and split protocols and ranks
completed runs (lower metric is better). `verify` checks the source archive, dataset
files, and registered artifacts. Runs preserve failed experiments, too.
Data and run artifacts are deliberately Git-ignored; archive them separately for
long-term retention. Reproduction requires the recorded input bytes, not just a
mutable source URL. Retrieve times and attribution are retained as provenance but
only file content and transformation recipes determine dataset identity.

## Train and use the physical transition model

```sh
uv sync --locked
uv run football-predictive-data
uv run football-predictive-train search
uv run football-predictive-train test
uv run football-predictive-train deploy
uv run football-predictive-sample --context '{"action":"dropback","yardline_100":65,"shotgun":1}' --n 3
```

The committed reports preserve this completed study. To reproduce in a fresh
checkout, first archive those reference reports with `mkdir -p experiments` and
`mv reports experiments/reference-reports`; then run the commands above.

Search trains on 2021–2023, compares candidates and blends on 2024, and freezes a
selection before the 2025 holdout is evaluated. Completed candidates can be reused
only when dataset, protocol, configuration, artifact hashes, and prediction keys
match. `search --extend-validation` archives a previous selection and adds
candidates **only before** any holdout evaluation. `test` refits the selection on
2021–2024 and refuses to overwrite a holdout report. `deploy` optionally refits on
2021–2025 and clearly labels the resulting artifact as lacking an independent test.

```python
import json
from pathlib import Path
from football_transition.predictive import load_model
import numpy as np

metadata = json.loads(Path('reports/deployment.json').read_text())
kernel = load_model(metadata['kernel_path'])  # trusted local artifacts only
rng = np.random.default_rng(7)
outcome = kernel.sample({'action': 'run', 'yardline_100': 55}, rng=rng)[0]
```

The output is a joint physical event sample with source provenance, support
information, and explicit unresolved cases. The MDP applies down/clock/penalty and
scoring-phase rules. Inputs such as `down`, `ydstogo`, or clock/score fields raise an
error. See [the model contract](model.md) for the action space, output
semantics, timing limits, rule integration, and observational-data limitations.
Results are in [the experiment report](../reports/results.md).
