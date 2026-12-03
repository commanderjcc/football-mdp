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

Down, distance, score and clock are deliberately **not** inputs. Their effect
on a play runs through the call choice (third-and-long draws deep passes and
deep coverage), which is the policy's job, and through the rules engine.
Keeping them out keeps the kernel a property of football plays, not of
situations, which is what a game-tree search needs: the tree chooses the calls,
and the kernel must answer "what happens if we call X against Y here?" The
feature-freeze studies (`docs/features.md`) found no held-out gain from team
strength, weather or stadium beyond these inputs.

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
| Out of bounds on a non-scoring play | Bernoulli by offense call × yardage bin | Beta, pooled rate, 20 pseudo-snaps | 2022–23 |
| log live seconds | Normal by mechanism × yardage bin × offense call | Normal-Inverse-Gamma, pooled mean and variance, κ = ν = 20 | 2022–23 |
| Defensive TD on a turnover | Bernoulli by mechanism × zone (≤20, 21–79, ≥80) × offense call | Beta, pooled zone rate, 20 pseudo-snaps | 2022–23 |
| Net yards of a non-scoring turnover (return included) | Categorical over 5-yard bins by mechanism × zone × offense call, truncated to the legal field when sampled | Dirichlet, pooled zone law, 30 pseudo-counts | 2022–23 |

The rules engine derives the clock state at the dead ball from these: running
after an in-bounds play, stopped after an incompletion or out of bounds (except
outside the final 2:00 of the first half and the final 5:00 of the game), as in
NFL Rule 4.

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
* NUTS (NumPyro), 4 chains, 500 warm-up and 500 draws each, target acceptance 0.9.
* Model comparison and simulation-based recovery use MAP fits of the same
  model (L-BFGS on the NumPyro potential), because they need many refits.

Reproduce:

```sh
uv sync --locked --group bayes
uv run --group bayes python scripts/kernel/fit.py            # NUTS -> data/kernel/posterior_train.npz
uv run --group bayes python scripts/kernel/build.py          # cell laws + conjugate posteriors
uv run --group bayes python scripts/kernel/evaluate.py       # reports/kernel/evaluation.json, figures
uv run --group bayes python scripts/kernel/identifiability.py
uv run --group bayes python scripts/transition/validate_drives.py --draws 20
```

<!-- RESULTS -->
