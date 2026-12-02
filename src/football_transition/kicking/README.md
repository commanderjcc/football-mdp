# NFL field-goal make probability

The model estimates the chance an ordinary, valid NFL field-goal attempt is made. Blocks count as failures. The training cohort keeps penalties where the kick result stands and excludes nullified and deleted plays, fair-catch free kicks, tries, and outcomes that lack a clear result. The probability is for an attempted kick and does not describe what happens on a miss, a block, or a play that never results in a kick.

## Predict

From the repository root, run `uv sync --locked --python 3.12`, then use the API in Python.

```python
from datetime import date

from football_transition.kicking import FieldGoalModel
from football_transition.mdp_optimized.weather.nflverse_game_weather import GameWeather

model = FieldGoalModel.load()
probability = model.predict_proba(
    52,
    game_date=date(2025, 9, 7),
    weather=GameWeather("exposed", temperature_f=45, wind_mph=12),
)
print(f"{probability:.1%}")
```

- Pass the **estimated kick distance in yards**, including the end zone and hold depth. If you only have yards to the opponent's goal line, add 18, the same conversion used in training. The API accepts distances greater than 18 and less than 118 yards. Within that interval, estimates below 19 or above 70 yards are extrapolations.
- Supply `GameWeather("exposed", ...)` for open-air conditions and `GameWeather("sheltered")` for a dome or closed roof. Wind is in mph, temperature is in °F, and `rain_reported` and `snow_reported` are optional booleans. Sheltered weather ignores outdoor measurements. Missing readings add no adjustment for those measurements. Omitting weather uses the reference curve at 60°F and 10 mph with no reported precipitation and no shelter adjustment.
- Set `intended_kicker_id` to the nflverse `kicker_player_id` for the player expected to take the kick. An unknown or omitted ID gets the population estimate. The bundled model has a fixed history cutoff of February 9, 2025. Predictions require a later game date. Retrain to include newer completed games.

## Training and evaluation

The model extends the explainable model's monotone distance spline and reuses the weather PR's game-weather parser. A report of rain or snow adds one precipitation term. An L2-regularized logistic fit estimates the population curve. For each kicker, an offset with prior precision 16 shrinks the difference between past results and weather-adjusted population expectations toward zero. The offset reflects historical performance, which can also reflect the snap, hold, blocking, venue, and attempt selection.

The comparison fit on NFL seasons 2018–2023 and scored 1,165 later attempts across 281 games in season 2024, including the postseason. It uses frozen pre-season kicker offsets for the entire holdout, with 1,001 attempts having a known kicker history and 19 blocks counted as failures. All variants scored the same attempts.

| Inputs | Log loss | Brier score | Mean make probability |
| --- | ---: | ---: | ---: |
| Distance | 0.37897 | 0.11883 | 83.02% |
| Distance and weather | 0.37691 | 0.11808 | 83.31% |
| Distance, weather and kicker history | 0.37698 | 0.11798 | 83.99% |

The observed make rate was 84.21%. The full model's paired log-loss difference versus distance alone was −0.00199 nats per attempt with a game-bootstrap 95% interval of [−0.00601, +0.00221]. The holdout did not establish an improvement from adding weather and history. The full model had slightly higher log loss and slightly lower Brier score than distance and weather alone. The training data provides game-level weather reports and lacks kick-time weather, wind relative to the kick direction, and publication timestamps. Use measurements available before the attempt for live predictions.

The bundled [model artifact](model.json) refits the full specification on 7,474 attempts from seasons 2018–2024 after the comparison. It contains the cutoff, coefficients, kicker offsets, source URLs and SHA-256 hashes, and holdout scores. Raw play-by-play stays outside Git.

To reproduce, obtain the listed `play_by_play_YYYY.parquet` files from the [nflverse PBP release](https://github.com/nflverse/nflverse-data/releases/tag/pbp) or the existing archived copies. Check their hashes against the artifact because release files can change. Run from the repository root.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python -m football_transition.kicking.train \
  --raw-root /path/to/archived/parquet/files \
  --output src/football_transition/kicking/model.json
```
