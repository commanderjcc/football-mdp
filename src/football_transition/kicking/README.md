See [NFL punt transitions](PUNT.md) for the joint punt model, including touchbacks and muffs.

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
    quarter=4,
    quarter_seconds_remaining=8,
)
print(f"{probability:.1%}")
```

- Pass the **estimated kick distance in yards**, including the end zone and hold depth. If you only have yards to the opponent's goal line, add 18, the same conversion used in training. The API accepts distances greater than 18 and less than 118 yards. Within that interval, estimates below 19 or above 70 yards are extrapolations.
- Supply `GameWeather("exposed", ...)` for open-air conditions and `GameWeather("sheltered")` for a dome or closed roof. Wind is in mph, temperature is in °F, and `rain_reported` and `snow_reported` are optional booleans. Sheltered weather ignores outdoor measurements. Missing readings add no adjustment for those measurements. Omitting weather uses the reference curve at 60°F and 10 mph with no reported precipitation and no shelter adjustment.
- Set `intended_kicker_id` to the nflverse `kicker_player_id` for the player expected to take the kick. An unknown or omitted ID gets the population estimate. The bundled model has a fixed history cutoff of February 9, 2025. Predictions require a later game date. Retrain to include newer completed games.
- Supply both `quarter` and `quarter_seconds_remaining` using the pre-snap game clock. Quarters 1–4 are regulation and 5 onward are overtime. The clock accepts 0–900 seconds. Omit both for a neutral clock adjustment.

## Training and evaluation

The model extends the core monotone distance spline (`football_transition.core.field_goal`) and reuses the weather PR's game-weather parser. A report of rain or snow adds one precipitation term. The clock contributes elapsed regulation time centered at halftime, separate linear ramps over the final two minutes of each half, and a single overtime adjustment. All overtime attempts share that adjustment. An L2-regularized logistic fit estimates the population curve. For each kicker, an offset with prior precision 16 shrinks the difference between past results and context-adjusted population expectations toward zero. The offset reflects historical performance, which can also reflect the snap, hold, blocking, venue, and attempt selection.

The comparison fit on NFL seasons 2018–2023 and scored 1,165 later attempts across 281 games in season 2024, including the postseason. It uses frozen pre-season kicker offsets for the entire holdout, with 1,001 attempts having a known kicker history and 19 blocks counted as failures. All variants scored the same attempts.

| Inputs | Log loss | Brier score | Mean make probability |
| --- | ---: | ---: | ---: |
| Distance | 0.37897 | 0.11883 | 83.02% |
| Distance and weather | 0.37691 | 0.11808 | 83.31% |
| Distance, weather and kicker history | 0.37698 | 0.11798 | 83.99% |
| Distance, weather, kicker history and clock | 0.37804 | 0.11858 | 84.12% |

The observed make rate was 84.21%. Adding clock context increased mean log loss by 0.00106 nats per attempt versus the matched model without clock, with a game-bootstrap 95% interval of [−0.00136, +0.00330]. The holdout did not establish a predictive gain from clock context. The fitted clock adjustments describe associations among attempted kicks and may reflect differences in which kicks teams attempt. The training data provides game-level weather reports and lacks kick-time weather, wind relative to the kick direction, and publication timestamps. Use measurements available before the attempt for live predictions.

The bundled [model artifact](model.json) refits the full specification on 7,474 attempts from seasons 2018–2024 after the comparison. It contains the cutoff, coefficients, kicker offsets, source URLs and SHA-256 hashes, and holdout scores. Raw play-by-play stays outside Git.

To reproduce, obtain the listed `play_by_play_YYYY.parquet` files from the [nflverse PBP release](https://github.com/nflverse/nflverse-data/releases/tag/pbp) or the existing archived copies. Check their hashes against the artifact because release files can change. Run from the repository root.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python -m football_transition.kicking.train \
  --raw-root /path/to/archived/parquet/files \
  --output src/football_transition/kicking/model.json
```

# NFL kickoff transition distribution

`KickoffModel` predicts a joint distribution over the **result of a clean,
counted kickoff**. Select standard versus onside, the kicking team's own-field
kick line, explicit rules, game weather, and an optional intended kicker ID.
Touchbacks have their own event; ordinary endpoints identify receiving- or
kicking-team possession and exact integer field position. Touchdowns and
safeties identify the scoring side. `sample` draws a reproducible endpoint.

```python
from datetime import date
import numpy as np
from football_transition.kicking import KickoffModel
from football_transition.mdp_optimized.weather.nflverse_game_weather import GameWeather

model = KickoffModel.load()
inputs = dict(
    kick_type="onside",                   # or "standard"
    rules="dynamic_2024",                 # or "traditional" (2021–2023)
    kick_from_own_yard=35,                 # safety kicks are typically from 20
    game_date=date(2025, 9, 7),            # must follow the snapshot cutoff
    weather=GameWeather("exposed", temperature_f=45, wind_mph=12),
    intended_kicker_id="00-0035659",       # nflverse kicker_player_id; optional
)
probabilities = model.probabilities(**inputs)
p_kicking_possession = sum(p for e, p in probabilities.items() if e.possession == "kicking")
endpoint = model.sample(rng=np.random.default_rng(42), **inputs)
```

`yardline_100` is the distance to the **new possessing team's opponent goal**:
receiving possession at its own 30 means 70; kicking recovery at its own 45
means 55. A touchback transfers possession to the receiving side. Scoring
endpoints have `possession=None`, `yardline_100=None`, and signed
`kicking_points` (+6/−6 for touchdowns, +2/−2 for safeties). External rules
administer the subsequent try/kickoff; the endpoint does not award a new first
down after a score. `probabilities` and `sample` retain the endpoint-only
interface; the clock APIs below return the coupled endpoint/clock law.

The kickoff API takes explicit rules. The composed transition defaults to the
rules in effect on the game date. Traditional supports receiving touchbacks at
the 25 (and 20 after a safety). Dynamic-2024 supports the 30 and the 20.
Dynamic-2025 moves the deep touchback to the 35 and keeps the 20 on a kick that
lands in the landing zone and goes into the end zone for a touchback.
No weather supplied uses the reference encoding described above for field goals.
The kick-line input allows 1–99; observations are predominantly at 35, so unusual
locations are extrapolations. Traditional and dynamic-2024 histories are frozen
through February 9, 2025. The 2025 calibration uses weeks 1–9, through November 3,
with a 2024 prior that moves the deep touchback to the 35. For dates before the
calibration is available, the model uses the remapped 2024 law. Histories are
separate by action and rules. Missing or unknown IDs use the population prior.

The model smooths matched action/rule endpoint counts with a Gaussian similarity
kernel over location, weather and strictly earlier-date kicker results, then
mixes 20% of the unconditioned histogram. History is a 20-attempt-shrunk touchback
rate for standard kicks or kicking-side recovery/score rate for onsides. It is an
observational kicking-unit summary, not an isolated causal kicker ability.
A single uniform pseudocount across the legal endpoint support keeps unseen
outcomes possible. Safeties and rare unobserved combinations can therefore have
positive prior probability without any observed examples; this is support
protection, not evidence of an estimated rare-event rate.

The [protocol](../../../reports/kickoff/protocol.md) fixes the estimator and
split before fitting. The [results](../../../reports/kickoff/results.json)
record source URLs/hashes, cohort attrition and matched controls. Raw PBP is not
bundled. The final artifact refits 11,053 eligible kickoffs from 2021–2024. It
excludes 421 penalized records and 60 unresolved endpoints from 11,534 kickoff
records; exclusions can include half-ending kicks and ambiguous next states.
Onside intent comes from explicit narrative text, never observed distance or
recovery. Non-scoring endpoints use the next meaningful same-half record,
including recovery possession. Ordering reuses the verified NFL `order_sequence`
policy (with source-order fallback for incomplete games); play IDs are not time
order. Administrative timeouts without state are skipped, while nullified snaps
and re-kicks remain barriers. This does not model penalties, re-kicks, declared
onside eligibility, tactical surprise, or kick-time wind direction. Archived
weather is a retrospective game-level proxy without publication timestamps;
live callers must supply conditions available at the decision time.

The late-2024 holdout has 1,438 attempts in 147 games, including only 26 onsides.
The requested full model has joint exact-endpoint log loss 2.09924 versus
2.06230 for action/rule counts alone (lower is better); the paired difference is
+0.03694 nats/kick, game-bootstrap 95% interval [+0.02200, +0.05199]. Event Brier
scores are 0.44284 versus 0.44910. Thus the added inputs **did not improve exact
transition prediction** in this comparison. The conditional model is available
for the requested interface, not promoted as superior to the simpler control.
No parameters were tuned against this holdout or the previously examined 2025
data. The 26 onside outcomes do not establish reliable conditional recovery
estimates, and the split cannot measure transport into a new rule regime.

Reproduce the snapshot and printed holdout results:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python \
  -m football_transition.kicking.train_kickoff --raw-root data/raw \
  --output src/football_transition/kicking/kickoff_model.json
```


## Game-clock interactions

Use `sample_transition` for a coupled endpoint and game-clock draw, or
`transition_probabilities` for the full discrete law. The inputs match the
endpoint API with the addition of the current **period** clock:

```python
transition = model.sample_transition(
    rng=np.random.default_rng(42), quarter_seconds_remaining=8, **inputs,
)
print(transition.endpoint)
print(transition.game_clock_seconds)  # seconds deducted, capped at time remaining
print(transition.next_clock_seconds)
print(transition.period_expired)
print(transition.clock_running)       # False: clean kickoffs stop the clock

joint = model.transition_probabilities(quarter_seconds_remaining=8, **inputs)
p_expired = sum(p for t, p in joint.items() if t.period_expired is True)
p_unknown_clock = sum(p for t, p in joint.items() if t.game_clock_seconds is None)
```

The caller supplies integer seconds from 1 to 900. This covers the current
period's clock without inferring the quarter, half or overtime rules. If a draw
uses more seconds than remain, `game_clock_seconds` equals the remaining time,
`next_clock_seconds=0`, and `period_expired=True`. **The physical return still
finishes**: clock expiration never truncates field position or erases a score.
The caller handles the try, new period, halftime/game end and next restart.
Between-play decisions and runoff are not included. Timing strategy, deliberately
wasting time, declared-onside eligibility, and tactical clock dependence of the
spatial law are not estimated by this extension.

Timing is conditional on the generated event, possession/scoring identity,
resulting field position, action/rules, and the same weather/history/location
context. Thus a return's duration is coupled to its endpoint. The head uses
same-event historical timing donors with field-position width 20 yards, mixed
with 20% matched-event timing counts. A fixed 0.1-total-count geometric prior
(proportional to `exp(-seconds/5)` on integer seconds 0–900) protects unseen
integer durations without a hard tail cutoff. This prior is an assumption,
not observed evidence for very long plays.

`clock_probabilities(endpoint, **inputs)` exposes the uncapped conditional
integer timing distribution; use the transition API to apply the current clock.
Touchbacks usually have zero game-clock consumption. The model preserves the
rare recorded nonzero touchback observations rather than forcing every
`touchback` endpoint to zero. Game-clock seconds do not measure ball flight or
wall-clock/live-play duration.

The timing labels use the immediate next raw record in verified chronology,
within the same period, only where clocks are valid, their difference is a
nonnegative integer, and the next clock is positive. Penalty narratives,
review/aborted records and period-end censoring have no timing label. An
administrative record's clock can provide the immediate post-kick reading even
when the endpoint lookup separately skips it. Quarter boundaries are never
subtracted. Of 11,053 endpoint donors, 11,032 have timing labels.

At least one observed timing donor in the same action/rule/event/possession/score
cell is required. An unsupported cell returns `None` from `clock_probabilities`;
its joint transition keeps its probability with clock fields and expiration
`None`. **Unknown timing is not zero**, and callers should inspect that mass
before treating the distribution as a complete clock model. This matters for
rare prior-only scoring/safety outcomes and previously unseen onside scores.
Version-1 endpoint-only artifacts also return unknown timing until refitted.

On the same already examined late-2024 assessment, 1,432 of 1,438 endpoints have
supported timing labels (three period-end censorings, two review/penalty
narratives and one unseen event cell are excluded). Timing integer log loss is
0.61712 versus 1.24791 for action/rule timing counts; CRPS is 0.26141 versus
1.44944 seconds. The paired timing log-loss difference is −0.63079 nats with a
game-bootstrap 95% interval [−0.67163, −0.59251]. These scores condition on the
observed endpoint and on timing availability; they do not validate the full
law for every outcome. The 25 scored onsides have worse timing log loss than
the control (1.37363 versus 1.17731), despite better aggregate timing scores.
No timing specification was tuned on these results. The exact-position
limitations above remain. Period-end donor observations are censored, so capping
uncensored draws is a rules approximation whose transport to the last few
seconds is not separately validated.
