# Transition-kernel boundary

The learned model receives exactly `action` and `yardline_100`. It predicts a
joint distribution of play mechanisms and enforced field displacement. Down,
distance, score and clock are deliberately absent from its predictor interface.
`football_transition.explainable.mdp.model_features` enforces this boundary.

`GameState` names the acting and opposing teams. Its field position is the number
of yards from the acting team to its opponent's goal line. On a kickoff the actor
is the **kicking** team, usually at `yardline_100=65`; this differs from raw nflverse
kickoff possession conventions. Scores follow the teams when the actor changes.
The state stores the quarter and **quarter** clock, rather than total game time.

`apply_outcome` implements ordinary regulation scrimmage down/distance changes,
turnover on downs, intrinsic turnovers including return displacement, scoring,
tries, kicks and possession changes. A change of possession flips the field:
`new_yardline_100 = 100 - (old_yardline_100 - gain)`. A punt or missed field goal
must supply **net enforced displacement**, including returns or the spot-of-kick
rule; using only `yards_gained` or kick length is incorrect. Scoring events impose
their corresponding goal-line endpoint. A borrowed non-scoring donor record that
finishes outside the field is rejected, so the sampler must condition on geometry.

```python
from football_transition.explainable.mdp import GameState, TransitionOutcome, apply_outcome, model_features

state = GameState("KC", "BUF", yardline_100=70, down=4, yards_to_go=1)
assert model_features(state, "run") == {"action": "run", "yardline_100": 70}
# Usually the outcome comes from the fitted kernel; timing is supplied separately.
next_state = apply_outcome(state, "run", TransitionOutcome("normal", 0), elapsed_seconds=4)
assert next_state.offense == "BUF"   # turnover on downs belongs to the rules
assert next_state.yardline_100 == 30
```

Timing is an explicit missing component. `elapsed_seconds` is required and means
live-play game-clock time; it is never filled with an observed snap-to-next-snap
gap. That gap includes tactical huddling, timeouts and period administration, so
learning it would leak the historical controller's decisions into the dynamics.
Between-play runoff and timeouts belong to a separate controller/timing layer.
The adapter reports whether the clock continues, restarts on the ready signal,
or remains stopped until the next snap for ordinary non-penalty plays.

The adapter is an integration contract, not a complete NFL officiating engine:

- Accepted penalties require an explicit `PenaltyEnforcement` giving replay,
  automatic-first-down or loss-of-down administration. Ambiguous/compound
  penalties, penalty clock runoffs, changes of possession during penalties and
  untimed extensions need an external officiating layer. A no-play record with
  unknown intended action is never a legal controller action.
- A kicking team's recovered punt needs an explicit new-series ruling. A retained
  blocked/missed field goal requires external down administration. Return
  touchdowns and ordinary kicks with known enforced end positions are supported.
- `advance_period` preserves state across Q1/Q3, requires the scheduled kicking
  team at halftime, and ends non-tied regulation. Tied regulation raises for an
  overtime rules layer. The adapter permits an untimed try after a 0:00 TD;
  whether a final try may be omitted is left to the caller.
- Safety-on-try, special fair-catch/free-kick cases, kickoff-rule eligibility,
  timeout inventories, challenges, injury/substitution rules and unusual scoring
  corrections are not inferred from the fitted outcome distribution.

The public data also does not identify causal outcomes under a chosen defensive
coverage or an unobserved offensive play design. An outcome kernel estimated
from these records averages over the defenses and situations historically faced
at each action/field location. Its omission of strategic state is intentional,
but it is an approximation to controlled dynamics, not evidence of causal
invariance across those omitted situations.

Accepted penalties that nullify a play are usually recorded as `no_play`, without
a reliably identifiable intended action. They are retained under the diagnostic
label `unattributed_penalty`, which a controller cannot select. Consequently,
sampling a run or dropback **does not include the full penalty hazard**: many
offensive holding and defensive pass-interference outcomes remain outside those
selectable action distributions. Their inclusion in the dataset and benchmark
does not make the kernel a complete game transition function. Deployment needs
reliable action attribution or an explicit exogenous penalty model, followed by
penalty enforcement; the fitted action-specific penalty frequencies must not be
interpreted as full-game penalty rates.

## Mathematical interface

For a complete implementation, the rules adapter would give

```text
P(s' | s, a) = sum_o integral 1{R(s, a, o, t) = s'} K(o | a, physical(s)) T(dt | o, a, physical(s)).
```

`R` administers deterministic game rules; `K` generates physical outcomes; `T`
generates live-play game-clock consumption. Between-play tempo, timeout and kick
choices belong to the controller and their own administration steps. This
benchmark validates only the mechanism/gain-bin part of `K`. The donor sampler
completes exact gain and some outcome flags empirically, while `T` must be supplied
externally. A separate nullifying-penalty hazard and officiating implementation
are still needed to make the expression a complete game transition function.

With both teams controlled, the desired physical kernel is
`K(o | offensive_call, defensive_call, physical_context)`. The current data contract
uses a broad observed offensive/kicking action and averages over historical
opponent responses. Replacing that average with a chosen defense requires
appropriate intended-call labels and an explicit observational-identification
assumption or stronger data. Merely adding realized coverage as an input would
not establish that identification.
