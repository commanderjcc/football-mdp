<p align="center">
  <img src="assets/logo.svg" width="120" height="120" alt="football-mdp logo: a football drawn as a posterior density contour with sampled draws, over P(s'|s,o,d)">
</p>

<h1 align="center">football-mdp</h1>

<p align="center">
  <b>A Bayesian transition model for end-of-half NFL play calling</b><br>
  Josh Christensen, CS 580
</p>

<p align="center">
  <a href="poster/poster.pdf"><b>Poster (PDF)</b></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproduce-the-results">Reproduce</a> ·
  <a href="#repository-layout">Layout</a> ·
  <a href="reports/">Reports</a> ·
  <a href="poster/study-notes.md">Study notes</a>
</p>

---

**football-mdp** predicts what happens on the next NFL snap. Given the game state, the offense's play call
and the defense's play call, it returns a probability distribution over the next state and the time that
runs off the clock. That is the transition function of a Markov decision process (MDP). A separate
game-theory project uses it to solve for the best play calls at the end of the second and fourth quarters.

[![Poster preview](poster/poster.png)](poster/poster.pdf)

## Contents

- [The problem](#the-problem)
- [How the model works](#how-the-model-works)
- [Data](#data)
- [Results](#results)
- [Quick start](#quick-start)
- [Reproduce the results](#reproduce-the-results)
- [Use the model in code](#use-the-model-in-code)
- [Repository layout](#repository-layout)
- [Working in this repository](#working-in-this-repository)
- [Data and licensing](#data-and-licensing)

## The problem

The game-theory solver needs

$$P\bigl(s_{t+1}, \Delta t \mid s_t, o, d\bigr)$$

where $s_t$ is the game state, $o$ is the offense call and $d$ is the defense call.

| Side | Calls |
| --- | --- |
| Offense $o$ | run, screen, short pass, deep pass |
| Defense $d$ | Prevent, aggressive, balanced man, balanced zone |

Most of this is easy. Downs, distance, scoring, penalties and the clock are fixed by the rulebook or
well predicted by simple fitted models. **The hard part is the yardage**: how far a play goes given two
play calls that are never recorded in public data.

The model sees only the two calls and field position. Down, distance, score and clock change *which* calls
the solver picks, not what a given call produces.

## How the model works

One snap passes through five steps. The blue steps are rules or simple fitted models. The orange step, the
scrimmage kernel, is the Bayesian model this project is about.

```mermaid
flowchart LR
    S["Game state s_t<br/>+ calls (o, d)"] --> P["Pre-snap foul?"]
    P --> K["Scrimmage kernel<br/>mechanism, yards, time"]
    K --> L["Live-ball foul?"]
    L --> R["Penalty enforcement<br/>and NFL rules engine"]
    R --> C["Between-play<br/>clock runoff"]
    C --> N["Next state s_t+1"]
    classDef easy fill:#e3f0fb,stroke:#2b6cb0,color:#1a202c
    classDef hard fill:#fdebd8,stroke:#c05621,color:#1a202c
    class P,L,R,C easy
    class K hard
```

Kickoffs, punts, field goals, extra points and two-point tries, kneels and spikes are separate branches.

### The scrimmage kernel: a hierarchical Bayesian ANOVA

The kernel predicts each snap in two stages.

**Stage 1, the mechanism.** What kind of result did the snap have?

| Mechanism | What happens next |
| --- | --- |
| Ordinary play (run, completion or scramble) | Stage 2 decides how many yards it gained |
| Incompletion | No gain, and the clock stops |
| Sack | A small separate model draws the loss |
| Interception | Possession changes |
| Lost fumble | Possession changes |

These are kept apart because they change the clock, the down and possession in different ways, and the
end-of-half solver cares about exactly those differences. Each training snap's mechanism is assigned by
rules on the recorded play-by-play fields ([`kernel/data.py`](src/football_transition/kernel/data.py)).

**Stage 2, the yards.** Given an ordinary play, the gain falls into one of 17 bins.

Both stages use the same log-odds equation, with one copy for each outcome:

$$\eta_{odf}=\beta+A_o+B_d+(AB)_{od}+(AF)_{of}+C_f$$

| Term | Meaning |
| --- | --- |
| $o$, $d$, $f$ | Offense call, defense call, and one of seven field bands by distance to the goal line (1–5, 6–10, 11–20, 21–50, 51–80, 81–95, 96–99) |
| $\beta$ | League baseline: how common the outcome is overall |
| $A_o$, $B_d$ | Main effect of each offense call and each defense call |
| $(AB)_{od}$ | Call-pair interaction: what is special about this matchup |
| $(AF)_{of}$ | Lets an offense call behave differently by field position, such as a deep pass near the goal line |
| $C_f$ | Field-position effect |

A softmax turns the scores into probabilities that sum to 1.

- **Hierarchical.** Each block of terms has a half-normal prior on its spread, and the spread is learned.
  If defense calls barely matter, every $B_d$ is pulled toward zero. Sparse cells, such as Prevent near
  the goal line, borrow strength from the main effects instead of producing wild estimates.
- **Soft labels.** A snap's call is a probability, not a fact. A snap that is 60% zone and 40% man adds
  0.6 of its outcome to the zone cell and 0.4 to the man cell.
- **Goal-line censoring.** Touchdowns are not a separate outcome. A play scores when its gain reaches the
  goal line, which cuts off the yardage distribution near the end zone (right panel below).
- **Uncertainty.** NUTS (a Hamiltonian Monte Carlo sampler in NumPyro) gives 4,000 posterior draws. Every
  downstream result can be recomputed per draw.

![Yards gained on completed plays at midfield and at the opponent's 8, where gains past the goal line become touchdowns](poster/figures/png/goal_line_censoring.png)

Out-of-bounds rates, live-play seconds, defensive touchdowns on turnovers and turnover return yards use
small conjugate models
([`kernel/conjugate.py`](src/football_transition/kernel/conjugate.py)). The full model is documented in
[docs/kernel.md](docs/kernel.md) and [`kernel/model.py`](src/football_transition/kernel/model.py).

<details>
<summary><b>The same idea in plain words</b></summary>

Picture a shelf of jars, one for every combination of offense call, defense call and spot on the field.
Every old play drops a marble in its jar, colored by what happened: normal play, incompletion, sack,
interception or lost fumble. When we are only 60% sure the defense played zone, 60% of the marble goes in
the zone jar and 40% in the man jar. Nearly empty jars, like Prevent near the goal line, are pulled toward
what Prevent does everywhere and what usually happens near the goal line. Instead of one answer per jar,
the model keeps 4,000 slightly different guesses that all fit the data. Where they disagree, we know we
are unsure.

</details>

## Data

nflverse play-by-play gives **172,696 snaps from 1,424 games (2021–25)**. Neither play call is in
play-by-play, so labels come from FTN charting, Big Data Bowl tracking with PFF coverage, Next Gen Stats and
40 plays of film review. Simple classifiers trained on those labels fill in the calls for every other snap.

![Share of snaps by label source and season, for offense and defense calls](poster/figures/png/label_sources.png)

The split is chronological: **fit on 2022–23, validate on 2024, test on 2025**. Offense calls are easy to
infer. Defense calls are not, so their labels are much softer, which matters later.

Each candidate context feature was tested on the 2024 holdout. Field position was kept. Team strength,
weather and stadium did not improve the held-out log score enough to keep.

![Held-out log-score gain for each candidate feature](poster/figures/png/feature_forest.png)

## Results

The *log score* is the average log-probability of what actually happened, in nats per snap. On held-out
data the offense call raises it by **0.29** and the defense call by only **0.004**.

### The simple components work

Given the observed play outcome, the rules engine's down, distance, yard line and score match the
following snap on **99.5%** of 101,855 adjacent complete snaps with no change of possession. The
between-play clock has a CRPS of **2.9 s**.

![Predicted and observed held-out rates for kicks, penalties and kernel outcomes](poster/figures/png/easy_scorecard.png)

### Model priors: which conclusions depend on assumptions?

Two kinds of choices were made before fitting: the priors, and how the unrecorded play calls are filled in.
The model was refit under other priors and other ways of labelling the calls. Dots are medians and bars are
90% intervals.

![Two claims refit under every prior and label alternative](poster/figures/png/prior_sensitivity.png)

- **Right:** given an ordinary play (run, completion or scramble), how much more often a deep pass than
  a short pass gains 10+ yards against Prevent at midfield. Every interval is well above zero, so
  *deep beats short* regardless of these choices.
- **Left:** the apparent edge for runs against Prevent over zone on 3rd & 5. Every interval includes zero,
  so it is not claimed.

### Identifiability: can soft labels recover defense effects?

Soft labels blend cells. The mixing matrix $M$ measures how much evidence stays in its own cell. Known
defense effects were simulated and refit with the true calls and with the soft labels.

![Recovered over true defense effect with true calls, soft labels, and the prediction from M](poster/figures/png/recovery_slopes.png)

True calls recover the effects. Soft labels keep only **53–76%** of each, as $M$ predicts (condition number
9.4). The Fisher information has rank 779 of 800. The 21 missing directions are long gains near the goal
line, where every such gain is a touchdown.

### Downstream application: does uncertainty change the best call?

Each situation is a one-play zero-sum game, solved once per posterior draw. A cell is the share of the 4,000
draws in which that call is played with non-zero probability.

![Share of posterior draws in which each call is part of the equilibrium, for four situations](poster/figures/png/decision_support.png)

The offense's plan (short on 3rd & 5 and 2nd & goal, deep otherwise) is robust: it costs at most 1.6
points of success probability in 95% of draws. The defense's plan is not. Prevent, the rarest defense in
training, is favored in 3 of 4 situations, but dropping it moves the game's value by under 1 point. So the
solver only allows Prevent where it was observed in the data.

### Calibration in the last two minutes

The kernel is not conditioned on the clock, so the last two minutes of each half are where it should be
worst. Each point is observed minus predicted, with a 95% interval.

![Observed minus predicted incompletion and out-of-bounds rates in the last two minutes and the rest of the game](poster/figures/png/end_of_half.png)

In the final two minutes of both halves the kernel predicts about 2–4 points too few incompletions. In the
last two minutes of Q2 it also predicts too few out-of-bounds plays among ordinary plays, by 3.0 points in
2024 and 1.6 in 2025, while Q4 is close overall. Both errors mean the simulated clock stops less often
than the real one ([report](reports/end-of-half-calibration/)).

### Why Prevent is hard

- **Rare:** only 579 weighted training snaps use it.
- **Subjective:** when the detector flags Prevent, film review agrees 82% of the time and NGS 23%.
- **Confounded:** the last two minutes shift outcomes even without Prevent, so the coverage's effect is
  hard to separate from the offense facing it.

![Weighted Prevent snaps by offense call and distance to the goal line](poster/figures/png/prevent_support.png)

### Conclusions

Rules and simple fitted models handle most of the transition. Yardage is calibrated overall, but defense
effects are weak and Prevent is barely identified. A solver should plan over posterior draws and only call
Prevent where it was observed.

Every study has a folder in [`reports/`](reports/) with its method, numbers and limitations:

| Report | Question |
| --- | --- |
| [kernel](reports/kernel/) | Held-out log score, calibration and identifiability of the Bayesian kernel |
| [transition](reports/transition/) | Do simulated 2024 drives match real ones? |
| [regulation-benchmark](reports/regulation-benchmark/) | Three-possession simulation after real 2025 kickoffs |
| [end-of-half-calibration](reports/end-of-half-calibration/) | Is the kernel calibrated in the last two minutes of each half? |
| [prevent-difficulty](reports/prevent-difficulty/) | Why Prevent estimates are hard to trust |
| [prior-sensitivity](reports/prior-sensitivity/) | Which conclusions depend on the priors and the imputed labels? |
| [decision-uncertainty](reports/decision-uncertainty/) | Does posterior uncertainty change the equilibrium play call? |
| [penalty](reports/penalty/), [kickoff](reports/kickoff/), [between-play-clock](reports/between-play-clock/) | The simple components |
| [playcall-imputation](reports/playcall-imputation/), [prevent-detection](reports/prevent-detection/) | How the unobserved calls are labelled |
| [field-position](reports/field-position/), [team-strength](reports/team-strength/), [weather](reports/weather/), [stadium](reports/stadium/) | Feature studies (only field position was kept) |

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). Compiling the poster also needs
[Tectonic](https://tectonic-typesetting.github.io/) or another XeLaTeX distribution.

```sh
git clone https://github.com/commanderjcc/football-mdp.git
cd football-mdp
uv sync --locked                 # core package and command-line tools
uv sync --locked --group bayes   # adds NumPyro and matplotlib for the kernel and figures
uv run pytest                    # 446 tests
uv run ruff check .              # lint
```

CI runs the same `ruff` and `pytest` commands on every pull request
([`.github/workflows/checks.yml`](.github/workflows/checks.yml)).

## Reproduce the results

Raw data and fitted models are Git-ignored, so a fresh clone rebuilds them. Run everything from the
repository root.

```sh
# 1. Download nflverse play-by-play and participation files into data/raw
uv run --no-project python scripts/download_data.py --seasons 2021 2022 2023 2024 2025

# 2. Build the snap-level dataset with soft call labels
#    FTN charting and Big Data Bowl files come from their providers; see docs/data.md and docs/core.md
uv run --locked python scripts/mdp_optimized/build_core_dataset.py \
  --pbp-root data/raw --ftn-root data/ftn --bdb-root data/bdb2025 \
  --schedules data/weather/nflverse_games.csv --weather-cache data/weather

# 3. Fit, evaluate and validate the Bayesian kernel (about 1 hour on 4 cores), written to data/kernel
bash scripts/kernel/pipeline.sh

# 4. Redraw the figures and compile the poster
uv run python poster/figures/make_figures.py
(cd poster && tectonic poster.tex)
```

Step 3 runs `fit.py`, `build.py`, `evaluate.py` on 2024 and 2025, `identifiability.py` and a drive
simulation, logging each to `data/kernel/*.log`. The other studies have their own scripts in
[`scripts/kernel/`](scripts/kernel/) and [`scripts/mdp_optimized/`](scripts/mdp_optimized/), and each
report's README gives its exact command.

## Use the model in code

```python
import numpy as np
from football_transition.kernel.sampler import ScrimmageKernel, rules_action
from football_transition.core.rules import apply_outcome

kernel = ScrimmageKernel.load("data/kernel")
rng = np.random.default_rng(0)

# state is a football_transition.core.rules.GameState
outcome, seconds = kernel.sample(state, "short", "prevent", rng)
next_state = apply_outcome(state, rules_action("short", outcome), outcome, elapsed_seconds=seconds)

# Fix every parameter at one joint posterior draw, to check a decision against parameter uncertainty
one_draw = kernel.draw(17, rng)
```

The full one-snap step, including penalties and the between-play clock, is
[`transition/step.py`](src/football_transition/transition/step.py).

## Repository layout

```
football-mdp/
├── src/football_transition/   the Python package
│   ├── core/                  snap dataset, NFL rules engine (rules.py), clock contracts
│   ├── kernel/                Bayesian scrimmage kernel: data prep, NumPyro model, conjugate parts, sampler
│   ├── penalty/               pre-snap and live-ball penalty models and enforcement
│   ├── kicking/               field goals, punts, kickoffs (including the 2025 dynamic kickoff), tries
│   ├── transition/            composed one-snap step, between-play clock, drives, special teams
│   ├── mdp_optimized/         play-call labelling, Prevent detector, imputation, feature studies
│   └── tracking.py            experiment tracker behind the football-exp command
├── scripts/                   command-line entry points (download, build, fit, evaluate, analyses)
├── reports/                   committed results: one folder per study with README, JSON and figures
├── docs/                      design documents
├── poster/                    poster.tex, figures/make_figures.py, study notes
├── tests/                     pytest suite, mirroring src/
└── assets/                    logo
```

| Document | Covers |
| --- | --- |
| [docs/data.md](docs/data.md) | Data sources and how to obtain them |
| [docs/core.md](docs/core.md) | The snap dataset, clock contract and dataset build flags |
| [docs/features.md](docs/features.md) | Every candidate feature and why it was kept or excluded |
| [docs/kernel.md](docs/kernel.md) | The Bayesian kernel in detail |
| [docs/pass-depth.md](docs/pass-depth.md) | How short and deep passes are defined |
| [docs/prevent-definition.md](docs/prevent-definition.md) | How Prevent is defined and detected |

## Working in this repository

- **Code goes in `src/football_transition/`**, in the subpackage for its component. Scripts in `scripts/`
  stay thin: they parse arguments, call the package and write results.
- **Tests mirror the package.** A module at `src/football_transition/kernel/model.py` is tested in
  `tests/kernel/`. Run `uv run pytest tests/kernel` for one area.
- **Every study gets a report folder** in `reports/<study>/` with a README covering the question, method,
  numbers and limitations, plus machine-readable JSON results.
- **Keep the time split.** Fit on 2022–23, validate on 2024 and touch 2025 only for final tests.
- **Track runs.** Runs record dataset hashes, source provenance, configuration, split protocol, package
  versions, metrics and artifact hashes under `experiments/<run-id>/`:

  ```sh
  uv run football-exp list
  uv run football-exp show RUN_ID
  uv run football-exp compare --metric validation_nll   # only ranks runs with identical data and splits
  uv run football-exp verify RUN_ID
  ```

- **Style:** `ruff` with a 110-character line length. Every module opens with a docstring explaining what it
  models.

## Data and licensing

Raw data are not redistributed. nflverse data are downloaded by `scripts/download_data.py`. FTN charting and
Big Data Bowl files must be obtained from their providers under their own terms. Committed reports contain
only aggregates and the project's own film-review labels.
