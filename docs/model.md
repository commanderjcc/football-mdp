# Current status

The original v1/v2 preparation is superseded by the
[chronology correction](chronology-correction.md). Original kernels are retained
for inspection; use an explicit corrected research-kernel path from its metadata.
The physical input/output contract below remains applicable.

# Transition model contract

This is a stochastic **physical outcome kernel**, composed with your game's rules
and controller. It does not choose a play or predict win probability. See
`reports/results.md` for measured model selection and final evaluation.

## Inputs

Required: `action`, `yardline_100` (distance from the acting team to its opponent's
goal, strictly between 0 and 100). For a kickoff, **the actor is the kicking team**;
a kick from its own 35 is `yardline_100=65`.

Actions: `run`, `dropback`, `punt`, `field_goal`, `kickoff`, `extra_point`,
`two_point_run`, `two_point_pass`, `kneel`, `spike`. Dropbacks include sacks and
scrambles. Two-point tries are separate from ordinary offense.

Optional physical context: `shotgun`, `offense_formation`, `offense_personnel`,
`defense_personnel`, `defenders_in_box`, `roof`, `surface`, `temp` (Fahrenheit),
`wind` (mph), `posteam` (actor), `defteam` (opponent), and
`kickoff_touchback_spot` (the rule's ordinary placement on the receiving team's
20/25/30/35). The default is 35, appropriate for the 2025 ordinary kickoff rule.
Legacy and landing-zone exceptions are handled separately when observed.

Omitted optional values remain unknown rather than being fabricated. The
selected model may use only a subset of these inputs. No down, distance-to-gain,
clock, timeouts, score, quarter, expected points, betting line, win probability,
realized throw depth, pressure, or post-snap coverage enters the predictors.
Unknown keys raise an error. Event labels are used internally for the
*autoregressive* yard distribution and integrated out during prediction.

The public sources do not consistently identify commanded inside runs, deep pass
concepts, or defensive calls before the snap. Those are not supported action
choices. Realized pass length or charted coverage would be a misleading substitute
for the controller's chosen action. More granular call data is needed to expand
the action space faithfully.

## Joint forecast and sampling

Candidate models estimate `P(event | physical context, action)` times
`P(yard bin | event, physical context, action)`. Empirical baselines estimate the
same joint distribution directly. Physical support masks remove illegal
cross-action events and gains crossing a goal line without a scoring event.

Sampling draws a joint cell and then a whole historical outcome from its
conditional donor pool, favoring similar field positions with an eight-yard
exponential kernel. Donors with usable timing are preferred when at least five
are available; measured wall-duration donors are preferred within that pool. This keeps event, returns, clock-stop observations, and duration
associated. Every donor carries its source game/play and dataset hash. An empty
cell backs off to the same event and interpolates within the chosen yard bin;
`support.warning` identifies interpolation or extrapolation. Sparse field support
and unseen kickoff regimes are also reported. These flags describe historical
support, not a calibrated epistemic uncertainty estimate.

Returned fields include event, physical ball displacement in actor coordinates,
score increments, possession/phase marker, measured `live_seconds` when available,
`game_clock_seconds` with its label/proxy kind,
out-of-bounds, penalty details, support, and source provenance. Touchdowns and
safeties end at their respective goal lines; ordinary sampled gains stay inside
the field. Standard missed field goals use the kick-spot/minimum-20 rule; extreme
unsupported kicking geometry is left unresolved.

Use a persistent NumPy random generator in rollouts. Reusing a fixed seed at every
step repeats the same random draw. `predict_events` provides event probabilities
without sampling.

## Rules the MDP must supply

- Down, line-to-gain, first downs, turnover on downs, possession phases, kick/try
  eligibility, and termination at half/game boundaries.
- Clock semantics: wall-timestamp play duration is a physical proxy. Target-only
  between-row clock deltas are used **only** for outcomes whose NFL rules guarantee
  a stopped clock (incompletions, turnovers, scoring, and qualifying kicks). Labels
  require the same game/quarter, a nonzero next clock, and a plausible interval;
  censored period-ending plays are excluded. Punt kick distance must be positive
  to establish that it crossed the line. Try runoff is zero. Ordinary run,
  completion and out-of-bounds deltas are never used: they can contain huddle time.
  Kickoff runoff differs from wall duration because the clock starts on legal
  touching; missing kickoff labels stay unknown. The sampler labels any ordinary
  wall-duration fallback explicitly. Add huddle/play-clock policy, timeouts,
  warnings, end-of-period timing and clock rules externally. Missing timing stays
  `None`. See [NFL Rule4 §§3–4](https://operations.nfl.com/the-rules/nfl-rulebook/).
- Penalty resolution. The public record exposes only one penalty type and an
  already-enforced yardage in many complex cases. `observed_enforced_yards` is a
  descriptive donor mark, not a rule instruction. Nullified pre-snap penalties
  whose intended action cannot be identified are omitted and counted in the
  audit. Delay of game and administrative events need external handling.
- Blocked kicks and ambiguous recovery/return chains marked
  `requires_rule_resolution=True`. Penalized outcomes have unresolved points and
  placement, with underlying donor event/points supplied for inspection. Do not
  silently treat them as completed ordinary plays.

`physical_possession` is relative to the actor. `scoring_phase` includes failed
tries because they also end the try phase. `unresolved` explicitly requires the
rules layer. Normal fourth-down failures remain physical possession `actor`;
the MDP then applies turnover on downs. In observed double turnovers, final
possession is retained when identifiable.

## Scope of the evidence

All validation/test games are later than training games. Configuration and
ensemble weights are selected on 2024, then refitted on 2021–2024 before the
single 2025 holdout evaluation. A deployment refit can subsequently include 2025;
that exact set of weights has no independent test season. Reports distinguish
these artifacts.

The primary proper score is clipped joint event/yard-bin negative log likelihood,
with event-only likelihood on rows whose physical displacement is unavailable.
Scoring and penalty events have a canonical yard mark; detailed return and penalty
marks are not separately optimized by this score. Event Brier scores, per-action
losses, game-level paired bootstrap intervals, and approximate nonpenalty
scrimmage yard CRPS provide diagnostics. The latter reconstructs bins at
midpoints and is not an exact donor-distribution CRPS. There is no claim that the
winning candidate is a globally optimal model or that rare events are solved.

Observational play-by-play still mixes defensive tactics and unrecorded play
choices. Removing game-state inputs does not identify counterfactual outcomes
under a new play-calling policy. A controller can exploit rare action/field
combinations; constrain optimization to supported regions or validate those
choices with richer data. Kickoff rule changes in 2024 and 2025 are a documented
distribution shift. This kernel is useful for building and testing the MDP, but
the public data does not provide a complete, context-independent rules engine.

## Restartable training

Completed event/yard heads are checkpointed separately under `data/checkpoints/`.
Checkpoint identity includes exact training/validation frame hashes, model source,
parameters, package versions and seed. Completed heads have integrity hashes;
CatBoost also writes periodic native training snapshots so interrupted heads can
resume. A restarted command creates a fresh tracked run while reusing only a
matching checkpoint. Checkpoints are local artifacts, not source-controlled files.
