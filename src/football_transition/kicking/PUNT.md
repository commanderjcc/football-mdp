# NFL punt transitions

`PuntModel` returns a joint probability distribution and samples complete punt
transitions, including game-clock consumption, from field position, game weather, and the intended punter's past
punts. The bundled snapshot uses 8,261 penalty-free NFL punts from 2021–2024,
including postseason games. It is a conditional punt model for future simulation;
it does not choose whether to punt.

```python
from datetime import date
import numpy as np
from football_transition.kicking import PuntModel
from football_transition.mdp_optimized.weather.nflverse_game_weather import GameWeather

model = PuntModel.load()
inputs = dict(
    game_date=date(2025, 9, 7),
    quarter=4,
    quarter_seconds_remaining=90,  # pre-snap quarter clock; clamp consumption at zero
    weather=GameWeather("exposed", temperature_f=45, wind_mph=15, rain_reported=True),
    intended_punter_id="00-0036750",  # nflverse punter_player_id; optional
)
law = model.predict_proba(65, **inputs)
print(sum(p for state, p in law.items() if state.outcome == "touchback"))
print(sum(p for state, p in law.items() if state.outcome == "muff"))
transition = model.sample(65, rng=np.random.default_rng(42), **inputs)
print(transition)
```

The input `yardline_100` is yards to the opponent's goal, strictly between 0 and
100. For example, 65 means punting from your own 35. Each `PuntTransition` has:

- `outcome`: `touchback`, `muff`, `blocked`, `fair_catch`, `downed`,
  `out_of_bounds`, or `return`. Explicit MUFF/MUFFS descriptions identify muffs;
  other return fumbles remain under `return`. A muff takes precedence over other
  outcome flags. Recoveries by either team are included.
- `possession`: `kicking` or `receiving`, relative to the original offense.
- `yardline_100`: integer yards to the opponent's goal **for the next possessing
  team**. Touchbacks give the receiving team 80 (its own 20), regardless of the
  input location. For scoring transitions this is `None`; possession names the
  scoring team and the controller must handle the try or ensuing kickoff.
- `points`: signed points from the kicking team's perspective, before a try.
  Return/blocked-punt touchdowns, kicking-team touchdowns and safeties are
  represented separately by this field.
- `game_clock_seconds`: sampled integer game-clock consumption, or `None` when
  timing support is unavailable. This is not wall time or elapsed live duration.
- `clock_running`: `False` for a score, possession change, or supported legal
  punt clock stop; `None` for an unresolved clock state. It describes the clock
  after the play, before the next snap.
- `quarter_seconds_remaining` and `period_ended`: when the input quarter clock is
  supplied and timing is supported, consumption is clamped to that clock and the
  resulting time/period-end flag is returned. Omit the input clock to get an
  unclamped consumption distribution with these two fields `None`.
- `requires_timing_resolution`: true when consumption or clock status is unknown.
  Callers must resolve that case; it never means a zero-second play.

Game dates must follow the snapshot's history cutoff, **2025-02-09**, to prevent
accidental use of future history. Unknown or omitted punter IDs use the
population law. An omitted weather reading uses the same reference encoding as
the field-goal model: 60°F, 10 mph, no reported precipitation, no shelter
adjustment. Sheltered inputs ignore outdoor readings. Game-level weather is a
retrospective proxy with no publication timestamp; use information available
before the punt for prospective predictions. Wind relative to kick direction,
hang time, coverage personnel and returner skill are not modeled.

## Method and cohort

Supply both `quarter` (1–4 regulation, 5 onward overtime) and the pre-snap
`quarter_seconds_remaining` to condition on clock context. The shared field-goal
encoding describes elapsed regulation time, final-two-minute ramps for each half,
and overtime. Omit `quarter` to marginalize historical clock context; supplying
only seconds still clamps consumption. Set `model.use_clock_context = False` to
disable the contextual weighting while retaining clock consumption. Contextual
weights use a Gaussian bandwidth of one per normalized encoding term. Missing
historical context adds no contextual penalty.

The population donor weights use a Gaussian distance in starting field position
with a 12-yard bandwidth. Weather adds a Gaussian similarity penalty over the
existing field-goal weather terms (shelter, wind per 10 mph above 10, temperature
per 20°F above 60, and reported precipitation). A known punter gets a mixture
of the population and that punter's normalized donor weights, with personal
share `n / (n + 80)` for `n` historical punts. That history captures team and
coverage effects as well as punter skill; it is not a causal player rating.

The donor's outcome, possession and points stay together. For non-scoring,
non-touchback punts, its net displacement is transferred to the input field
position, clipped to the legal interior of the field, and smoothed with a
2-yard Gaussian over integer next spots. Scoring and touchback outcomes remain
point masses. The returned joint law sums to one. Fixed bandwidths and prior
strength were specified before scoring the holdout. No tuning on 2024 is used.

Timing extends that law with a conditional distribution given the generated
outcome × possession × points cell, keeping unresolved kick crossings in a
separate cell; blocked flags also remain separate even when the outcome is a muff.
It uses qualified clock labels and the same
position/weather/history donor weights, with a one-second Gaussian smoothing of
integer observations over 0..900. At least 10 qualified training labels are
required in the cell. Timing and next spot are conditionally independent given
that cell and the input features; timing is not drawn independently of outcome.
Summing over clock states reproduces the physical law. Use `include_clock=False`
for that marginal alone.

Labels reuse [the existing timing evidence recipe](../predictive/timing_v4_data.py):
corrected NFL ordering, immediate next raw-row quarter clock, clean rule-stop
plays, valid integer clock readings, same quarter, and a strictly positive next
clock. Reviews, penalties, deleted/aborted plays, blocked kicks, unverified kick
crossings and period-end censoring are excluded from timing fitting, while their
physical transitions remain in the punt law. Zero observations are retained at
source clock resolution. There is no wall-time fallback or arbitrary 40-second
label cap. These observations identify game-clock consumption on the supported
cohort; live elapsed time and between-play/controller runoff remain unmodeled.
The clock stops after a legal punt across the line, so no huddle runoff is added.
Blocked kicks and rare scoring/recovery cells below the support threshold return
`game_clock_seconds=None`; clock-stop status can still be known from a score or
possession change. Near-period clamping is a simulation rule, not an independent
validation of censored period-ending durations. The controller advances the
period/half/game and handles untimed downs or penalties.

Preparation reuses the repository's corrected NFL `order_sequence` chronology,
including stable source-order ties and whole-game source-order fallback. Next
physical/penalty records supply the next team's actual starting spot, allowing
muff recoveries and blocked kicks without trusting `kick_distance-return_yards`.
Deleted and nullified punts and **all punts with penalty flags** are excluded.
Non-scoring punts without an observable next possession in the same half are
excluded (17 total excluded unresolved/half-ending records across these years).
Replay reversals use the final description after `REVERSED.` to replace stale
outcome flags and ignore overturned muff text. Scoring records use pre/post
score differences. A game controller needs separate
penalty and half/game advancement logic; this kernel does not decide those outcomes.

## Chronological evidence

Fit on 6,329 punts from 2021–2023; score the same 1,932 punts across 282 games in
2024 for each specification, with frozen history throughout the holdout. Joint
log loss scores outcome × possession × points × 10-yard next-position bin (nats;
lower is better). Zero target mass uses a declared `1e-12` probability floor.
Exact-yard smoothing is a simulation completion, not independently validated
exact-yard calibration.

| Inputs | Joint log loss |
| --- | ---: |
| Position and population punt history | 2.61328 |
| Position, weather and population history | 2.60722 |
| Position, weather and punter-specific history | 2.62139 |
| Position, weather, punter history and clock context | 2.62423 |

The full-minus-position difference is +0.01095 nats with a paired game-bootstrap
95% interval of [−0.00552, +0.02631]. This holdout **does not establish improvement**
from the full specification. Adding pre-snap clock context versus the otherwise identical full model changes
physical log loss by +0.00284 nats, with a paired game-bootstrap 95% interval of
[−0.00038, +0.00623]; it does not establish predictive improvement either.
Punter personalization worsened the point estimate;
the full specification is supplied to meet the requested history- and clock-conditioned
interface, not as a claim of superiority. `PuntModel.use_history = False` disables
personalization for a loaded snapshot if a population estimate is preferred.
The full model predicts touchbacks on 7.46% of holdout punts (observed 8.18%),
muffs on 2.42% (observed 2.12%) and blocks on 0.49% (observed 0.62%).
Rare events have limited samples and must not be treated as precise estimates.

After evaluation, the bundled [snapshot](punt_model.json) refits on all four
seasons. It records source URLs/SHA-256 hashes, cohort and chronology audits,
parameters, holdout scores and bootstrap results. Raw data stays outside Git.
Reproduce with the archived nflverse parquet files matching those hashes:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python \
  -m football_transition.kicking.punt_train \
  --raw-root /path/to/archived/parquet/files \
  --output src/football_transition/kicking/punt_model.json
```


## Clock validation

The same frozen 2021–2023 fit has 1,888 qualified 2024 clock observations. Of
those, 1,887 belong to supported outcome/possession/score cells; one rare scoring
cell is unsupported. The other 44 physical holdout punts lack a qualified clock
label and are not scored as if their duration were known. Full-snapshot timing
uses 8,102 qualified labels after refitting on all four years.

On the matched 1,887 observations, the full timing model has integer log loss
1.75310 nats and mean absolute error of its conditional expected clock consumption
1.10520 seconds. Mean predicted consumption is 9.36659 seconds versus 9.25119
observed. Predicted means and errors use the same period clamp as the public
transition law. Position-only timing scores 1.74514 nats; adding weather scores 1.74471.
This comparison does not establish a timing benefit from personalization either.
The schema-2 artifact includes the clock labels, coverage/exclusion audit, recipe
identifier, minimum support and smoothing settings, and chronological scores.
