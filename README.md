<img src="assets/icon.svg" width="64" height="64" alt="">

# football-mdp

A probabilistic model of what happens on the next NFL snap, built as the transition function of a Markov
decision process (MDP). Given the game state, the offense's play call and the defense's play call, it gives a
distribution over the next state and the time that runs off the clock. A downstream game-theory project uses
it to solve for end-of-half (Q2 and Q4) coaching decisions.

**Poster:** [poster/poster.pdf](poster/poster.pdf) · study notes: [poster/study-notes.md](poster/study-notes.md)

## The model in one picture

```
state, offense call (run / screen / short / deep), defense call (Prevent / aggressive / man / zone)
   │
   ├─ penalty model: pre-snap foul? ─────────────────────────────────────┐
   ├─ Bayesian scrimmage kernel: mechanism → yards / TD / safety          │
   │                             → out of bounds, live-play seconds        │
   ├─ penalty model: live foul, accept or decline ────────────────────────┤
   ├─ rules engine: next down, distance, score, possession, clock state ──┤
   └─ between-play clock ─────────────────────────────────────────────────┘
special teams (kickoffs, punts, field goals, tries) and kneels/spikes are separate branches
```

- **Easy parts** (rules engine, kicks, penalties, clock) are low-dimensional and mostly fixed by the rulebook.
  Each is a rule or a simple fitted model, validated on a held-out season.
- **The hard part** is yards gained given two calls that are never recorded. Calls are soft-labelled from
  charting, tracking and pre-snap evidence, and a hierarchical Bayesian ANOVA (NumPyro, NUTS) learns
  the outcome distribution by offense call × defense call × field band, treating the goal lines as censoring.
- **Uncertainty** is carried as posterior draws (`ScrimmageKernel.draw(i)`), so a solver can check
  whether its recommended call survives parameter uncertainty.

Data: nflverse play-by-play and participation 2021–25, FTN charting, Big Data Bowl tracking, Next Gen Stats.
Split: fit 2022–23, validate 2024, test 2025.

## Repository map

| Path | What it holds |
| --- | --- |
| `src/football_transition/core/` | Snap-level dataset build, NFL rules engine (`rules.py`), clock and live-time contracts |
| `src/football_transition/kernel/` | Bayesian scrimmage kernel: data prep, NumPyro model, conjugate parts, sampler |
| `src/football_transition/penalty/` | Pre-snap and live penalty models and enforcement |
| `src/football_transition/kicking/` | Field goals, punts, kickoffs (including the 2025 dynamic kickoff), tries |
| `src/football_transition/transition/` | The composed one-snap `step`, between-play clock, drives, special-teams branch |
| `src/football_transition/mdp_optimized/` | Play-call labelling (offense, defense, Prevent detector, imputation) and feature studies |
| `src/football_transition/tracking.py` | Dependency-free experiment tracker (`football-exp` CLI) |
| `scripts/` | Command-line entry points: data download, dataset build, kernel fit/evaluate, analyses |
| `reports/` | Committed results: one folder per study, each with a README, JSON results and figures |
| `docs/` | Design documents: [data](docs/data.md), [core dataset](docs/core.md), [features](docs/features.md), [kernel](docs/kernel.md), [pass depth](docs/pass-depth.md), [Prevent definition](docs/prevent-definition.md) |
| `poster/` | The 48 × 36 in poster source, figure script and presenter notes |
| `tests/` | pytest suite mirroring `src/` |

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked                      # core install
uv sync --locked --group bayes        # + NumPyro and matplotlib for the kernel and figures
uv run pytest                         # test suite
uv run ruff check .                   # lint
```

Reproduce the pipeline (raw data and fitted artifacts are Git-ignored):

```sh
# 1. download nflverse play-by-play and participation (see docs/data.md for FTN / BDB inputs)
uv run --no-project python scripts/download_data.py --seasons 2021 2022 2023 2024 2025
# 2. build the snap-level dataset with soft call labels (flags in docs/core.md)
uv run --locked python scripts/mdp_optimized/build_core_dataset.py --pbp-root data/raw ...
# 3. fit, evaluate and validate the Bayesian kernel (~1 hour on 4 cores)
bash scripts/kernel/pipeline.sh
# 4. redraw the poster figures and compile the poster
uv run python poster/figures/make_figures.py && (cd poster && tectonic poster.tex)
```

Sample one snap from a fitted kernel:

```python
import numpy as np
from football_transition.kernel.sampler import ScrimmageKernel, rules_action
from football_transition.core.rules import apply_outcome

kernel = ScrimmageKernel.load("data/kernel")
rng = np.random.default_rng(0)
outcome, seconds = kernel.sample(state, "short", "prevent", rng)   # state: core.rules.GameState
next_state = apply_outcome(state, rules_action("short", outcome), outcome, elapsed_seconds=seconds)
one_draw = kernel.draw(17, rng)   # every parameter fixed at one joint posterior draw
```

## Results

Each folder in `reports/` has a README with the method, numbers and limitations. The main ones:

| Report | Question |
| --- | --- |
| [kernel](reports/kernel/) | Held-out log score, calibration, identifiability of the Bayesian kernel |
| [transition](reports/transition/) | Do simulated 2024 drives match real ones? |
| [regulation-benchmark](reports/regulation-benchmark/) | Three-possession simulation after real 2025 kickoffs |
| [end-of-half-calibration](reports/end-of-half-calibration/) | Is the kernel calibrated in the last two minutes of each half? |
| [prevent-difficulty](reports/prevent-difficulty/) | Why Prevent-defense estimates are hard to trust |
| [prior-sensitivity](reports/prior-sensitivity/) | Which conclusions depend on the priors and the imputed call labels? |
| [decision-uncertainty](reports/decision-uncertainty/) | Does posterior uncertainty change the equilibrium play call? |
| [penalty](reports/penalty/), [kickoff](reports/kickoff/), [between-play-clock](reports/between-play-clock/) | The "easy" components |
| [playcall-imputation](reports/playcall-imputation/), [prevent-detection](reports/prevent-detection/) | How the unobserved calls are labelled |
| [field-position](reports/field-position/), [team-strength](reports/team-strength/), [weather](reports/weather/), [stadium](reports/stadium/) | Feature studies (only field position was kept) |

## Experiment tracking

Runs record dataset hashes, source provenance, configuration, split protocol, package versions, metrics
and artifact hashes under `experiments/<run-id>/`, with a snapshot of the source.

```sh
uv run football-exp list
uv run football-exp show RUN_ID
uv run football-exp compare --metric validation_nll
uv run football-exp verify RUN_ID
```

`compare` only ranks runs with identical dataset identities and split protocols. Data and run artifacts are
Git-ignored; archive them separately. See `src/football_transition/tracking.py` for the Python API.

## Data and licensing notes

Raw data are not redistributed here. nflverse data are downloaded by `scripts/download_data.py`; FTN charting
and Big Data Bowl files must be obtained from their providers under their own terms. Committed reports contain
aggregates and the project's own film-review labels.
