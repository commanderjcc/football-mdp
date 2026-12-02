# Superseded preparation

The original v2 results remain preserved, but its transition-label preparation is
superseded by the [chronology correction](chronology-correction.md). Read the new
audit/refit before relying on the historical conclusions below.

# Bounded second model batch

V1 remains available through its original kernels, bundle and reports. V2 is a
separate retrospective development study; the already examined 2025 season is
excluded from training, calibration and assessment.

The frozen [protocol](../reports/v2/protocol.json) declares two folds before fitting:
train 2021/calibrate 2022/assess 2023 and train 2021–2022/calibrate 2023/assess 2024.
Every base model remains fixed between its calibration and assessment seasons.
The historical v1 architecture was selected using 2024, so even these chronological
folds are retrospective development evidence rather than untouched tests.

Four complementary CatBoost variants share the same capacity, regularization,
seed, smoothing and rows: normalized context control; geometry; numeric personnel
main effects; and personnel-versus-box interactions added to the main-effects
control. Each is blended 50/50 with the same physical LightGBM reference. Missing
inputs remain explicit, and identical covered plays are also compared separately.
No feature uses down, distance-to-gain, clock, score, or post-snap observations.

Calibration compares the fixed v1 mixture, a fixed 10% field-prior smoothing
control, an earlier-season global mixture, action-specific weights shrunk toward
that global mixture, and an unshrunk action control. Sparse actions inherit the
global weights. Calibration hyperparameters and promotion guards are fixed in
the protocol, not selected on later assessment outcomes.

Fits run sequentially with one CPU thread. Existing tracking records source and
dataset hashes, exact configuration, seed, protocol, complete forecasts, fitted
artifacts, metadata and failed runs. Completed runs and training checkpoints can
be reused after restart. The results include joint log loss, event Brier scores,
per-action comparisons, rare-event and tail reliability, common-coverage results,
and paired game-cluster bootstrap intervals. V1 preservation hashes are checked
before and after the batch. No v2 candidate overwrites the deployed kernel
automatically.

```sh
# The protocol is already declared and committed.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.v2_research run
uv run python -m football_transition.predictive.v2_report
```

Read [the v2 findings](../reports/v2/results.md) and
[the v1 results](../reports/results.md) as separate studies.
