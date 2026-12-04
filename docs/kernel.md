# Bayesian scrimmage transition kernel

The kernel is the learned part of the MDP's transition function. Given the
offense's call, the defense's call and the field position of a scrimmage snap,
it gives a probability distribution over what happens on the play, before
penalties: the mechanism, the yards gained (including touchdowns and safeties),
whether the ball carrier went out of bounds, the live-play seconds, and for
turnovers, where the other team takes over. The deterministic NFL rules engine
(`core.rules.apply_outcome`) turns that outcome into the next game state
(down, distance, score, possession, clock state). Penalties, punts, kickoffs,
field goals and tries are separate models composed around the kernel in
`football_transition.transition.step`.

```
state, offense call, defense call
   │
   ├─ penalty model: pre-snap foul? ──────────────────────────────┐
   ├─ kernel: mechanism → yards / TD / safety → OOB, live seconds │
   ├─ penalty model: live foul, accept or decline ────────────────┤
   └─ rules engine: next down, distance, score, possession, clock ┘
```

## What the kernel conditions on, and why

**Inputs:** offense call *o* ∈ {run, screen, short, deep}, defense call *d* ∈
{Prevent, aggressive, balanced man, balanced zone}, and field band *f* (seven
bands of `yardline_100`: 1–5, 6–10, 11–20, 21–50, 51–80, 81–95, 96–99).

Down, distance, score and clock are deliberately **not** inputs to the call-dependent
laws (mechanism, yardage, sack depth). Their effect on a play runs through the call
choice (third-and-long draws deep passes and deep coverage), which is the policy's
job, and through the rules engine. Keeping them out keeps the call-dependent kernel a
property of football plays, not of situations, which is what a game-tree search
needs: the tree chooses the calls, and the kernel must answer "what happens if we
call X against Y here?" The downstream out-of-bounds rate does condition on three
coarse clock buckets (below) because ball carriers deliberately get out of bounds or
stay in bounds inside NFL Rule 4's clock-stop windows. The feature-freeze studies
(`docs/features.md`) found no held-out gain from team strength, weather or stadium
beyond these inputs.

Field position enters because the field physically truncates gains (you cannot
gain 30 yards from the 10) and because defenses compress near the goal line.

## Model

### Mechanism (NUTS)

Each snap ends in one of five mechanisms *m* ∈ {play, incomplete, sack,
interception, lost fumble}, where "play" covers runs, completions and
scrambles. With "play" as the reference category,

  logit-vector η(o, d, f) = β + A_o + B_d + (AB)_{od} + (AF)_{of} + C_f,
  P(m | o, d, f) = softmax(η).

This is a Bayesian ANOVA (Gelman 2005). Every block has its own half-normal
scale (A_o ~ N(0, σ_A²) with σ_A ~ HalfNormal(1), per category), so the data
decide how much each factor matters, and sparse cells such as Prevent or red-zone
screens shrink toward the main effects instead of being estimated from a
handful of snaps. Field-band effects C_f are a Gaussian random walk over the
ordered bands, so adjacent bands borrow strength. All blocks are non-centered
for NUTS.

### Yards gained on a play, with the goal lines as censoring (NUTS)

Gains live on an integer grid from −99 to +99 yards, grouped into 17 bins
(≤ −11, −10…−6, −5…−2, −1, 0, 1, 2, 3, 4, 5–6, 7–9, 10–14, 15–19, 20–29, 30–39,
40–59, 60+). The bin probabilities have the same ANOVA structure as the
mechanism. A bin spreads its mass evenly over its yards, except the deep-loss
bin, which decays geometrically.

The goal lines are treated as **censoring**: at yardline *y*, a touchdown is
the event G ≥ y and a safety is G ≤ y − 100. So

  P(TD | o, d, y) = Σ_{g ≥ y} p(g | o, d, f(y)).

Touchdowns and safeties therefore come out of the same yardage law as ordinary
gains, and the touchdown probability changes smoothly, yard by yard, as the
ball approaches the goal line. Separate "TD" categories per band could not do
that. Sack depth uses the same construction with five bins (≤ 0 yards) by
offense call and field band.

### Conjugate components

These depend mostly on the realized mechanism and yards, not on the calls, so
each uses a closed-form posterior. The prior for each cell is centered on the
pooled estimate, with a fixed pseudo-count (partial pooling).

| Quantity | Likelihood | Prior / pooling | Data |
|---|---|---|---|
| Out of bounds on a non-scoring play | Bernoulli by clock bucket × offense call × yardage bin | Beta, pooled (offense call × yardage bin) rate, 20 pseudo-snaps | 2022–23 |
| log live seconds | Normal by mechanism × yardage bin × offense call | Normal-Inverse-Gamma, pooled mean and variance, κ = ν = 20 | 2022–23 |
| Defensive TD on a turnover | Bernoulli by mechanism × zone (≤20, 21–79, ≥80) × offense call | Beta, pooled zone rate, 20 pseudo-snaps | 2022–23 |
| Net yards of a non-scoring turnover (return included) | Categorical over 5-yard bins by mechanism × zone × offense call, truncated to the legal field when sampled | Dirichlet, pooled zone law, 30 pseudo-counts | 2022–23 |

The rules engine derives the clock state at the dead ball from these: running
after an in-bounds play, stopped after an incompletion or out of bounds (except
outside the final 2:00 of the first half and the final 5:00 of the game), as in
NFL Rule 4.

The out-of-bounds clock buckets mirror those Rule 4 windows in the 2022–23 training
data (50,575 non-scoring plays):

* **`under_2m`** (`quarter` ∈ {2, 4} and `seconds_remaining < 120`, 4,436 plays,
  OOB rate 0.219): ball carriers seek the sideline once the two-minute warning has
  passed (Q2 `< 120` is 0.243, Q4 `< 120` is 0.177). Snaps at exactly `120.0` s
  behave like the pre-warning regime in the training data (Q2 `== 120` is 0.150 vs
  0.138 for Q2 `> 120`; Q4 `== 120` is 0.116 vs 0.110 for Q4 `(120, 300]`), so the
  cut is strictly `< 120`.
* **`q4_2_to_5m`** (`quarter == 4` and `120 <= seconds_remaining <= 300`, 3,429 plays,
  OOB rate 0.111): although Rule 4 protects the clock stop inside Q4's final 5:00,
  leading offenses dominate this window and stay in bounds to drain the clock,
  pulling the OOB rate below baseline.
* **`other`** (all remaining snaps—Q1, Q3, Q2 `>= 120`, Q4 `> 300`, OT—42,710 plays,
  OOB rate 0.137).

Each cell centers its Beta prior on the pooled `(offense call, yardage bin)` posterior
mean with 20 pseudo-snaps, so sparse bins borrow strength across clock buckets.

### Soft labels

Calls are not observed directly. Each snap carries offense weights *w_io* and
defense weights *w_id* (charted, tracking-derived or imputed; see
`docs/core.md`). The kernel uses the weighted (fractional) likelihood
Σ_i Σ_{o,d} w_io w_id log p(y_i | o, d, f_i), the documented interface of
`core.dataset.expand_weighted`. Every component is a categorical or exponential-
family law, so this likelihood depends on the data only through weighted
counts. NUTS runs on a few small tensors instead of 104k × 16 rows.

## Fitting

* Train 2022–2023, validate 2024, test 2025 (scored once, at the end). 2021 is excluded: it has
  no FTN charting and no live-time labels, so its screen, pass-depth and sack/scramble call labels
  are imputed differently. Dropping it improved the 2024 log score by 0.0099 nats/snap
  (game-clustered 95% CI 0.0089–0.0108), twice the whole defense-call effect.
* NUTS (NumPyro), 4 chains, 1,000 warm-up and 1,000 draws each, target acceptance 0.9.
* Model comparison and simulation-based recovery use MAP fits of the same
  model (L-BFGS on the NumPyro potential), because they need many refits.

Reproduce:

```sh
uv sync --locked --group bayes
bash scripts/kernel/pipeline.sh   # fit, build, evaluate (2024 and 2025), identifiability, drives; ~1 h
```

## Results

All numbers are from `reports/kernel/` and `reports/transition/` for the final
fit (train 2022–23, 69,545 snaps).

### Convergence

No divergences in 4 × 1,000 draws (`nuts_diagnostics.json`). Mechanism and sack
probabilities have R̂ ≤ 1.004 and ESS ≥ 1,082. Yardage probabilities have
R̂ ≤ 1.009 in every band except the two nearest the goal line (R̂ up to 1.07).
That band is where the likelihood only sees the *sum* of the long-gain bins,
because each of them means a touchdown. The sum itself has R̂ 1.014–1.018. The
poorly mixing directions are exactly the non-identified ones in the Fisher
analysis below, and no quantity the rules engine or a game tree uses depends on
how that sum is split (`cell_diagnostics.json`).

### Held-out prediction

Mean log score per snap of the scored target (mechanism plus yardage bin, or
the touchdown/safety tail). Intervals are game-clustered bootstrap 95% CIs
(285 games per season). The target probabilities sum to one at every yardline
(`tests/kernel`), so these are proper scores.

| | 2024 validation | 2025 test |
|---|---|---|
| Field position only | −2.613 | −2.605 |
| + offense call | −2.321 (+0.293 [0.286, 0.299]) | −2.346 (+0.259 [0.253, 0.265]) |
| + defense call (full model) | −2.317 (+0.0043 [0.0035, 0.0051]) | −2.341 (+0.0051 [0.0042, 0.0059]) |
| Full model, NUTS posterior predictive | −2.317 (vs MAP: +0.0000 [−0.0006, +0.0006]) | −2.341 |

* The defense call adds a small but clearly nonzero amount on both held-out
  seasons. The identifiability analysis explains why it is small.
* The offense-call gain is inflated by construction: short/deep labels use the
  realized first-read air yards, and sack/scramble labels use the time to the QB
  event (`docs/pass-depth.md`). Read it as "the call labels are informative",
  not as pre-snap predictive power.
* Event rates on 2025: incomplete 0.187 predicted vs 0.179 observed, sack 0.037
  vs 0.037, interception 0.012 vs 0.011, offense TD 0.042 vs 0.040, gain ≥ 10 or
  TD 0.223 vs 0.218 (`figures/calibration.png` shows deciles on 2024). The
  league threw fewer incompletions in 2024–25 than in 2022–23. Sack
  probabilities are under-dispersed at the extremes (top decile 0.15 predicted vs
  0.25 observed), consistent with labels partly built from sack timing (#67) and
  with the attenuation described next.

#### Out-of-bounds clock conditioning

Held-out Bernoulli log score per non-scoring play (`out_of_bounds`, clock-conditioned
vs pooled across clock), with game-clustered bootstrap 95% CIs (285 games/season):

| Scope | 2024 validation (n = 25,059) | 2025 test (n = 24,613) |
|---|---|---|
| Overall | −0.3578 vs −0.3587 (+0.00092 [+0.00028, +0.00156]) | −0.3473 vs −0.3476 (+0.00031 [−0.00024, +0.00085]) |
| `under_2m` | −0.4504 vs −0.4562 (+0.00577 [−0.00048, +0.01180]) | −0.4333 vs −0.4297 (−0.00359 [−0.00913, +0.00195]) |
| `q4_2_to_5m` | −0.3123 vs −0.3150 (+0.00270 [−0.00110, +0.00653]) | −0.2776 vs −0.2835 (+0.00590 [+0.00268, +0.00906]) |
| `other` | −0.3517 vs −0.3520 (+0.00026 [+0.00002, +0.00049]) | −0.3438 vs −0.3441 (+0.00028 [+0.00005, +0.00052]) |

In the `under_2m` window, the clock-conditioned model shifts the mean predicted OOB
rate from 0.182 (pooled) to 0.212 on 2024 (observed 0.206; Brier 0.1475 vs 0.1501)
and 0.211 on 2025 (observed 0.188; Brier 0.1413 vs 0.1398). By predicted quartile on
2024: 0.025 vs 0.026, 0.185 vs 0.160, 0.281 vs 0.272, 0.340 vs 0.353; on 2025: 0.026 vs
0.021, 0.193 vs 0.165, 0.279 vs 0.271, 0.337 vs 0.284. The 2025 `< 2:00` observed rate
dropped relative to 2022–24, leaving the overall 2025 95% CI spanning zero.

### Identifiability

**1. Soft labels mix the cells.** With fractional weights, the saturated
estimate of cell *c* has expectation θ̂_c = Σ_c′ M[c, c′] θ_c′, where
M[c, c′] = Σ_i w_ic w_ic′ / Σ_i w_ic. This holds when the weights are calibrated
probabilities and the outcome is independent of the evidence behind the weights,
given the true call. The derivation is exact only for the saturated per-cell
estimator; the ANOVA model pools further. The diagonal of M is the share of a
cell's evidence that truly belongs to that cell. If M is invertible, the bias
could in principle be undone with M⁻¹. Any M ≠ I biases the naive fit.

| Defense label source | Snaps | cond(M), supported cells | Diagonal for man coverage |
|---|---|---|---|
| Charted (BDB 2022 chart and tracking) | 14,796 | 1.6 | 1.00 (run), 0.87–0.98 (passes) |
| Imputed (three-class model) | 156,524 | 9.4 | 0.20 (screen) to 0.48 (short) |

Imputed balanced-man cells take most of their evidence from zone and aggressive
snaps (`figures/mixing_matrix.png`). The independence assumption is reasonable
for the **defense** labels: the imputer uses pre-snap personnel and situation,
and the charts use coverage, not the play's result. It is **not** reasonable for
the offense pass-depth labels (see above). So this analysis is only applied to
defense contrasts.

**2. Simulation-based recovery confirms the attenuation.** Each training snap's
calls were drawn from its weights and its outcome from the fitted model. The
model was then refit (MAP) with the true one-hot calls and with the soft
weights, across five replicates. Slopes of recovered vs true defense contrasts
at midfield (`figures/recovery.png`):

| Quantity | True calls | Soft labels | Predicted from M |
|---|---|---|---|
| P(incomplete) | 1.01 | 0.53 | 0.56 |
| P(sack) | 0.93 | 0.75 | 0.80 |
| P(interception) | 0.99 | 0.74 | 0.74 |
| P(gain ≥ 10 \| play) | 1.01 | 0.76 | 0.81 |

The model recovers defense effects when the calls are known. With the labels we
actually have, it shrinks them by roughly 20–50%, about what M predicts. **The
fitted defense effects are therefore conservative (biased toward zero).** The
simulation shares the independence assumption above, so it cannot detect bias
from labels built using outcomes.

**3. Structural identifiability of the parameterization.** Only the 4 × 4 × 7
cell logits enter the likelihood. The ANOVA blocks span 40 dimensions per
category (functions of (o, d) plus functions of (o, f)), so 800 of the 1,200
effect parameters of the mechanism and yardage laws are identifiable. The rest
are gauge freedoms that only the hierarchical prior pins down. The Fisher
information at the MAP has numerical rank **779**. The 21 missing directions are
all long-gain yardage logits in the two bands nearest the goal line (1–5 and
6–10 yards to go): those gains are always censored into "touchdown", so only
their sum is identified (`figures/fisher_spectrum.png`). The identified
eigenvalues span 7.2 decades, a sloppy spectrum. This rank argument concerns the
parameterization and the censoring, not the soft labels. Rank would be full
even with uninformative uniform weights, which is why analyses 1–2 exist.

**4. Practical identifiability (posterior contraction).** At midfield, posterior
standard deviations of cell probabilities are 0.05–13% of their prior standard
deviations (`figures/contraction.png`). Prevent cells and screen cells are the
least contracted, the cells with the least weighted support, so their estimates
lean most on pooling.

### Uncertainty quantification

* **Cell-level credible intervals** (`figures/cell_intervals.png`,
  `evaluation.json["midfield_cells"]`): 90% intervals for every offense × defense
  pair at the offense's own 20–49.
* **A strategy-relevant payoff matrix:** P(convert 3rd & 5 from the own 35),
  median and 90% CrI (`figures/payoff_third_and_5.png`).

  | | Prevent | Aggressive | Man | Zone |
  |---|---|---|---|---|
  | run | 0.44 [0.39, 0.51] | 0.36 [0.35, 0.36] | 0.38 [0.37, 0.39] | 0.40 [0.39, 0.41] |
  | screen | 0.50 [0.44, 0.56] | 0.46 [0.44, 0.48] | 0.47 [0.43, 0.50] | 0.48 [0.46, 0.50] |
  | short | 0.51 [0.47, 0.56] | 0.55 [0.54, 0.56] | 0.52 [0.51, 0.54] | 0.57 [0.56, 0.58] |
  | deep | 0.40 [0.36, 0.44] | 0.39 [0.37, 0.40] | 0.40 [0.39, 0.42] | 0.44 [0.43, 0.45] |

  Because of the attenuation above, the true spread across defense columns is
  likely wider than shown.
* **Propagation to drives.** `ScrimmageKernel.draw(i)` fixes one joint
  posterior draw (NUTS cells plus conjugate draws). The validation runs 20
  draws, each simulating all 2024 drive starts twice.

### Whole-transition validation: 2024 drives

The full transition function (kernel, penalty model, punts, kickoffs, field
goals, tries and the rules engine) is driven by a behaviour-cloned policy: calls
by down and distance, and 4th-down choices by distance and field position, from
2021–23. It is seeded from the first snap of each of 1,519 real 2024 drives that
followed a kickoff in Q1 or Q3, two simulations per drive start for each of 20
posterior draws (60,760 drives).

For comparison with nflverse's drive-result categories, a punt muff recovered
by the kicking team continues the simulated possession and receives its eventual
result label, rather than `Punt`. nflverse splits that possession into separate
drives, so validation joins consecutive same-team segments after a muff or
return fumble and uses the final segment's result:

| Drive result | Real 2024 | Simulated | Posterior 90% |
|---|---|---|---|
| Touchdown | 0.255 | 0.250 | [0.238, 0.267] |
| Field goal | 0.158 | 0.155 | [0.145, 0.169] |
| Punt | 0.395 | 0.395 | [0.372, 0.406] |
| Turnover | 0.114 | 0.113 | [0.105, 0.122] |
| Turnover on downs | 0.047 | 0.055 | [0.048, 0.061] |
| Other (missed FG, safety, end of half) | 0.030 | 0.032 | [0.028, 0.036] |

* Every rate except turnover on downs is within its interval; that one is just
  above it. The behaviour-cloned 4th-down choices are coarse.
* The between-draw spread (e.g. 0.009 for TD) matches the Monte Carlo spread
  within a draw (0.008). So with 3,038 drives per draw, parameter uncertainty is
  not distinguishable from simulation noise at the drive level: posterior
  uncertainty in the kernel moves drive outcomes by well under a percentage point.
* Simulated drives average 7.14 snaps vs 6.44 in nflverse's `drive_play_count`.
  That count leaves out accepted-penalty "no play" snaps (0.81 per 2024 drive);
  counting them, real drives average about 7.15.

## Limitations and open items

A kneel loses one yard. A kneel from the offense's own 1-yard line or closer
results in a safety.

* **Between-play clock** is a 30 s placeholder (`transition/drive.py`). The
  separate runoff model (huddle, hurry-up, timeouts) belongs to the controller
  and is not built.
* **Overtime** is not supported by the rules engine.
* **Rules-engine gaps** found while composing the special-teams models: a safety
  by the kicking team on a punt or kickoff, a live foul on the last play of a
  period, block returns on field goals, defensive two-point returns, and
  penalties on kicks, tries, kneels and spikes. Each is flagged in
  `StepResult.info` rather than hidden.
* **Labels:** offense depth and sack/scramble labels use outcomes, and defense
  labels are mostly imputed. The defense effects are attenuated, and the
  offense effects are partly circular.
* **The call-dependent kernel ignores down, distance, clock and score by design.**
  Only the downstream out-of-bounds rate conditions on the three Rule 4 clock
  buckets. The drive validation shows that, combined with a situational policy,
  this reproduces real drive outcomes.

