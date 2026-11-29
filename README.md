<img src="assets/icon.svg" width="64" height="64" alt="">

# test-football-model

## Goal

Predict a probability distribution for yards gained on an NFL quarterback dropback, including sacks and scrambles. Evaluate forecasts with and without logged defensive coverage, while distinguishing information available by the snap from retrospective labels.

## Requirements

- Model signed integer yards conditional on a dropback, with outcomes bounded by the two goal lines.
- Use a chronological split: fit on 2023, select on 2024, and evaluate fixed fits on 2025; examine completed 2026 weeks separately.
- Compare candidates on the same cohort and yardage grid using mean CRPS, calibration, and paired game-level bootstrap intervals.
- Avoid outcome leakage: exclude realized pass depth and same-play outcomes from pre-snap forecasts. Treat logged coverage as retrospective unless its availability at prediction time is established.
- Compute team-quality features from prior games only and fit standardization on training data.
- Document source data, joins, cohort rules, missing values, and field availability so comparisons can be reproduced and interpreted.

See the [data and feature guide](docs/data.md) and [field inventory](docs/data-fields.md).
