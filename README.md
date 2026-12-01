<img src="assets/icon.svg" width="64" height="64" alt="">

# test-football-model

## Goal

Model a football game as a Markov decision process (MDP) and predict the probability distribution of transitions between plays. Given the current game state, offensive and defensive play calls, and context such as team strength, the model should describe the next game state: for example, where the next play starts and how much time runs off the clock.

A play call is a broad category of action, such as an inside run or deep pass on offense and Cover-0 or drop eight on defense. The goal covers every snap, including special teams.

## Requirements

- Predict distributions over next-play states and elapsed time, conditioned on the current state, both teams’ play calls, and relevant context.
- Account for every kind of snap, including offensive plays, kicks, and other special-teams plays.
- Use NFL play-by-play and participation data while preserving the source records for inspection.
- Document data sources, coverage, and limitations, and provide a repeatable way to obtain the data.

See the [dataset guide](docs/data.md) for sources and download instructions.

## Experiment tracking

Install with `uv sync --locked`. The tracker has no runtime dependencies or server.

```python
from pathlib import Path
from football_transition.tracking import Run, register_dataset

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
status, and registered artifact hashes. `source.zip` preserves the actual source
bytes, including dirty and untracked files; the Git commit alone is insufficient.
Secrets in `.env*`, data, experiments, symlinks, and ignored files are excluded from
snapshots. Follow normal secret hygiene for source and configuration.

## Literature

The [football modeling literature review](docs/literature-review.md) compares
transition modeling with research on yardage distributions, end-zone boundaries,
penalties, and kicking, and lists open studies and evidence gaps. It was written
against the parked explainable and predictive families from PR #9.

## Development

```sh
uv run football-exp list
uv run football-exp show RUN_ID
uv run football-exp compare --metric validation_nll
uv run football-exp verify RUN_ID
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
