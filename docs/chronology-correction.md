# Chronology correction supersedes the original preparation

The original v1/v2 preparation sorted plays by `play_id` when deriving next spots
and clock labels. NFL supplies `order_sequence` specifically to fix out-of-order
records. The correction uses that sequence per game, original source order for
ties, and whole-game source-order fallback if any sequence is unavailable.
Duplicate game/play keys and missing identifiers are rejected.

The original datasets, weights, bundles and reports remain byte-for-byte preserved
for inspection. Their performance and transition-label conclusions are superseded
by the [corrected audit and refit](../reports/chronology-v3/results.md). Use the
[status record](../reports/chronology-v3/supersession.json) to identify affected
artifacts. The examined 2025 season is historical; it is not a new untouched test.

Corrected preparation is schema/recipe version 2, under
`data/processed/chronology-v3/`. It leaves `data/processed/plays.parquet` and its old
manifest intact. `football-data` now defaults to the new directory and refuses to
overwrite a registered destination. Raw source records and their hashes are
unchanged. Corrected timing uses the same chronology function as endpoints.

The refit is deliberately bounded: the existing physical LightGBM, normalized
context CatBoost and field-position prior on the same pre-2025 rolling folds,
followed by fixed/global/action-specific mixture comparisons. Hyperparameters and
calibration strengths are unchanged. Every candidate sees identical corrected
rows. Legacy saved forecasts are also replayed on the corrected labels to
separate label corrections from refitting and training-row order effects.

```sh
# Prepare only if the new dataset has not already been registered.
uv run football-data
# The corrected protocol is already declared and committed.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.chronology_research run
uv run python -m football_transition.predictive.chronology_report
uv run python -m football_transition.predictive.chronology_candidate
```

After supersession is recorded, the default legacy sampler is blocked. Supply an
explicit `--model` path from `reports/chronology-v3/candidate.json` to use the
corrected research kernel, or an explicit historical model path for intentional
reproduction. The legacy training CLI refuses new fits on its superseded data;
reproduce historical studies from their archived source snapshots. This avoids
silently combining corrected source with the old transition labels.

No correction is a complete validation of complex penalties, recovery chains or
all endpoint assumptions. Those limitations remain explicit in the model contract.

Replaying the declared preservation checks requires the original local datasets
and experiment artifacts enumerated in `protocol.json`; a fresh Git clone alone
does not contain those ignored binary artifacts. Restore the recorded bytes from
the preserved workspace/store before reproducing the old/new comparison.
