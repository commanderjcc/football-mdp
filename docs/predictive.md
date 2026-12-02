<img src="../assets/icon.svg" width="64" height="64" alt="">

# test-football-model

**Chronology correction:** the original v1/v2 transition labels are superseded.
See [the correction guide](chronology-correction.md) and
[corrected results](../reports/chronology-v3/results.md). Original artifacts remain
preserved with the source needed to replay them. Current preparation writes a
separately registered corrected dataset.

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

## Sample the corrected physical transition model

Restore the original local run, kernel and registered data for the [corrected
candidate](../reports/chronology-v3/candidate.json) at the paths recorded in
its metadata. Then verify the run and pass the kernel path explicitly.

```sh
uv sync --locked --python 3.12
candidate_field() {
  uv run python -c 'import json, sys; print(json.load(open("reports/chronology-v3/candidate.json"))[sys.argv[1]])' "$1"
}
uv run football-predictive-exp verify "$(candidate_field run_id)" &&
  uv run football-predictive-sample --model "$(candidate_field kernel_path)" \
    --context '{"action":"dropback","yardline_100":65,"shotgun":1}' --n 3
```

For reproduction, follow the [chronology-v3 workflow](chronology-correction.md).
`football-predictive-data` prepares the versioned dataset in
`data/processed/chronology-v3/`, and the study uses
`football_transition.predictive.chronology_research`. The `search`, `test`, and
`deploy` commands belong to the original v1 workflow. To replay them, use the
archived source and its registered dataset.

The output is a joint physical event sample with source provenance, support
information, and explicit unresolved cases. The MDP applies down/clock/penalty and
scoring-phase rules. Inputs such as `down`, `ydstogo`, or clock/score fields raise an
error. See [the model contract](model.md) for the action space, output
semantics, timing limits, rule integration, and observational-data limitations.
Results are in [the corrected experiment report](../reports/chronology-v3/results.md).
