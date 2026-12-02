# NFL punt transitions

`PuntModel` returns a joint probability distribution and samples complete punt
transitions from field position, game weather, and the intended punter's past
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

Game dates must follow the snapshot's history cutoff, **2025-02-09**, to prevent
accidental use of future history. Unknown or omitted punter IDs use the
population law. An omitted weather reading uses the same reference encoding as
the field-goal model: 60°F, 10 mph, no reported precipitation, no shelter
adjustment. Sheltered inputs ignore outdoor readings. Game-level weather is a
retrospective proxy with no publication timestamp; use information available
before the punt for prospective predictions. Wind relative to kick direction,
hang time, coverage personnel, returner skill and clock effects are not modeled.

## Method and cohort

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
penalty, half-ending and clock logic; this kernel does not model those outcomes.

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

The full-minus-position difference is +0.00811 nats with a paired game-bootstrap
95% interval of [−0.00767, +0.02261]. This holdout **does not establish improvement**
from the full specification. Punter personalization worsened the point estimate;
the full specification is supplied to meet the requested history-conditioned
interface, not as a claim of superiority. `PuntModel.use_history = False` disables
personalization for a loaded snapshot if a population estimate is preferred.
The full model predicts touchbacks on 7.45% of holdout punts (observed 8.18%),
muffs on 2.46% (observed 2.12%) and blocks on 0.49% (observed 0.62%).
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
