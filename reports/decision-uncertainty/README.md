# Does posterior uncertainty change the coaching decision?

Posterior uncertainty changes the selected equilibrium supports in all four illustrative states; the posterior-mean offenses are short on 3rd & 5 and 2nd & goal, and deep on 3rd & 10 and the two-minute chunk objective. The defense de-attenuation bound adds screen to the mean offense mix on 3rd & 5 and 2nd & goal, while the other two mean offense calls remain deep; these are conditional model decisions, not validated coaching recommendations.

Refs #36 and #77. All intervals below are equal-tailed posterior **90% credible intervals**, conditional on the shipped model and fixed labels; percentages are success probabilities unless stated.

## Reproduce

From the repository root, with the existing read-only `data/kernel/cells.npz`:

```sh
uv sync --locked
uv run --with matplotlib python scripts/kernel/decision_uncertainty.py
```

No refit, raw-data access or NumPyro is needed. The script reads the recovery slope from `reports/kernel/identifiability.json`, records input SHA-256 hashes, and uses every posterior draw. It writes `results.json` (all quoted analysis numbers), `draws.npz` (every draw's payoff, value, mixtures and pure best responses), this README, and PNG/PDF figures. Defense arrays and best-response indices use [aggressive, balanced_man, balanced_zone] when Prevent is removed; otherwise all arrays follow the call order in `results.json`. No random sampling is used; reruns produce byte-identical JSON. Plotting uses the existing optional matplotlib dependency via uv.

## Payoffs and game

The offense maximizes and defense minimizes a one-play success probability. The states, in offense-relative coordinates, are 3rd & 5 at own 35 (P first down or offensive TD), 3rd & 10 at midfield (same objective), 2nd & goal at opponent 8 (P offensive TD), and 1st & 10 at own 25 (P gain ≥ 15 yards or offensive TD). The last is a two-minute **chunk-play proxy**: a clock-stop bonus would require an arbitrary yards-per-second exchange rate without a continuation value. This is not an MDP, end-of-half win probability, or a full coaching policy.

For each draw, integrate the integer gain PMF from `kernel.sampler.integer_pmf` against `legal_outcome` plus `core.rules.apply_outcome`, then multiply by ordinary-play mechanism mass. Incompletions, sacks, turnovers and safeties score zero. TD tails are folded at the goal line; conjugate OOB, clock and turnover-return parameters integrate out because they cannot change these rewards. This reproduces the penalty-free 3rd-and-5 machinery in `scripts/kernel/evaluate.py`. The maximum difference from every existing rounded cell interval is **0.000**. There is no held-out comparison here, so game-clustered bootstrap CIs and 2024/2025 splits do not apply.

Each of the **4,000** joint draws yields a 4×4 game (4×3 when Prevent is removed). SciPy `linprog(method='highs-ds')` solves the row LP and its inequality dual gives the defense mix. An exploitability-gap check guards each solution. Exact pure saddles choose the first row/column in the stored call order; other degeneracies use the deterministic simplex vertex. No jitter changes the payoffs. Supports use weight > 1e-7. Nonunique optima can have other supports, so support probabilities describe this selection rule, not uniquely identified optimal action sets.

For **each scenario separately**, the reference is the equilibrium of its posterior-mean payoff matrix (mean of products, not product of mean kernel parameters). Each draw's pure best response is against that fixed mean opponent mix; ties within 1e-10 choose the first call. Support flips and best-response flips are reported separately and as a union. A near tie can flip without material cost; regret below is the draw-optimal value minus the mean offense strategy's worst-case value, or the mean defense strategy's worst-case value minus the draw-optimal value.

## Baseline decision uncertainty

| State | Value, median [90% CrI], % | Mean offense / defense | Either support flip, % | Offense / defense best-response flip, % | Any decision flip, % |
|---|---|---|---:|---:|---:|
| 3rd & 5 · own 35 | 51.19 [48.07, 53.01] | short 100.0% / prevent 100.0% | 63.88 | 34.90 / 38.20 | 63.88 |
| 3rd & 10 · midfield | 27.64 [25.36, 28.93] | deep 100.0% / prevent 100.0% | 77.10 | 32.92 / 54.70 | 77.10 |
| 2nd & goal · opponent 8 | 25.02 [22.19, 27.81] | short 100.0% / prevent 100.0% | 75.67 | 45.10 / 49.38 | 75.67 |
| Two-minute chunk · own 25 | 22.57 [20.48, 23.60] | deep 100.0% / zone 100.0% | 37.62 | 0.00 / 37.62 | 37.62 |

| State | Side / call | Weight median [90% CrI], % | P(in support), % |
|---|---|---|---:|
| 3rd & 5 · own 35 | offense / run | 0.00 [0.00, 0.00] | 0.60 |
| 3rd & 5 · own 35 | offense / screen | 0.00 [0.00, 50.55] | 25.10 |
| 3rd & 5 · own 35 | offense / short | 100.00 [49.45, 100.00] | 99.88 |
| 3rd & 5 · own 35 | offense / deep | 0.00 [0.00, 0.00] | 0.00 |
| 3rd & 5 · own 35 | defense / prevent | 70.31 [0.00, 100.00] | 61.80 |
| 3rd & 5 · own 35 | defense / aggressive | 0.00 [0.00, 0.00] | 3.43 |
| 3rd & 5 · own 35 | defense / balanced_man | 28.60 [0.00, 100.00] | 60.32 |
| 3rd & 5 · own 35 | defense / balanced_zone | 0.00 [0.00, 0.00] | 0.03 |
| 3rd & 10 · midfield | offense / run | 0.00 [0.00, 0.00] | 0.00 |
| 3rd & 10 · midfield | offense / screen | 0.00 [0.00, 0.00] | 1.50 |
| 3rd & 10 · midfield | offense / short | 0.00 [0.00, 100.00] | 49.33 |
| 3rd & 10 · midfield | offense / deep | 99.35 [0.00, 100.00] | 94.67 |
| 3rd & 10 · midfield | defense / prevent | 0.00 [0.00, 100.00] | 49.78 |
| 3rd & 10 · midfield | defense / aggressive | 0.00 [0.00, 87.90] | 25.77 |
| 3rd & 10 · midfield | defense / balanced_man | 0.00 [0.00, 100.00] | 33.92 |
| 3rd & 10 · midfield | defense / balanced_zone | 0.00 [0.00, 100.00] | 36.02 |
| 2nd & goal · opponent 8 | offense / run | 0.00 [0.00, 0.00] | 0.03 |
| 2nd & goal · opponent 8 | offense / screen | 0.00 [0.00, 71.47] | 27.47 |
| 2nd & goal · opponent 8 | offense / short | 100.00 [21.94, 100.00] | 97.35 |
| 2nd & goal · opponent 8 | offense / deep | 0.00 [0.00, 0.00] | 3.30 |
| 2nd & goal · opponent 8 | defense / prevent | 0.00 [0.00, 100.00] | 49.02 |
| 2nd & goal · opponent 8 | defense / aggressive | 0.00 [0.00, 0.00] | 3.33 |
| 2nd & goal · opponent 8 | defense / balanced_man | 70.74 [0.00, 100.00] | 69.88 |
| 2nd & goal · opponent 8 | defense / balanced_zone | 0.00 [0.00, 9.71] | 5.92 |
| Two-minute chunk · own 25 | offense / run | 0.00 [0.00, 0.00] | 0.00 |
| Two-minute chunk · own 25 | offense / screen | 0.00 [0.00, 0.00] | 0.00 |
| Two-minute chunk · own 25 | offense / short | 0.00 [0.00, 0.00] | 0.00 |
| Two-minute chunk · own 25 | offense / deep | 100.00 [100.00, 100.00] | 100.00 |
| Two-minute chunk · own 25 | defense / prevent | 0.00 [0.00, 100.00] | 29.90 |
| Two-minute chunk · own 25 | defense / aggressive | 0.00 [0.00, 0.00] | 0.73 |
| Two-minute chunk · own 25 | defense / balanced_man | 0.00 [0.00, 100.00] | 7.00 |
| Two-minute chunk · own 25 | defense / balanced_zone | 100.00 [0.00, 100.00] | 62.38 |

| State | Regret of mean offense strategy, pp [90% CrI] | Regret of mean defense strategy, pp [90% CrI] |
|---|---|---|
| 3rd & 5 · own 35 | 0.00 [0.00, 1.42] | 0.59 [0.00, 5.15] |
| 3rd & 10 · midfield | 0.00 [0.00, 1.54] | 0.79 [0.00, 4.27] |
| 2nd & goal · opponent 8 | 0.00 [0.00, 1.63] | 1.28 [0.00, 6.38] |
| Two-minute chunk · own 25 | 0.00 [0.00, 0.00] | 0.00 [0.00, 2.39] |

## Sensitivity bounds

Prevent removal deletes its column. Low/high Prevent pins **each payoff cell in that column** to its marginal posterior 5th/95th percentile, keeping the other columns paired by draw. These are simultaneous, deliberately adversarial marginal endpoints, not joint credible events or refitted posteriors. The low endpoint collapses the central 90% value interval in these states, while rare draws can retain different values and supports; the zero-width interval is a consequence of pinning, not certainty.

For the de-attenuation bound, within each draw and offense row, use `clip(row_mean + (cell - row_mean) / slope, 0, 1)`. We use the strongest attenuation among the headline recovery quantities, the incompletion soft-label slope **0.530502**, uniformly on payoff contrasts. There is no measured recovery slope for these success payoffs: using the incompletion slope outside midfield and for these composite tails is an explicit stress assumption. Clipping can shift row means. This is a **sensitivity bound under the calibrated-label / conditional independence assumption, not an estimate, formal identified set, or evidence of corrected true calls**. It neither reverses the full mixing matrix nor repairs outcome-informed offensive labels.

| State | Scenario | Value, median [90% CrI], % | Mean offense / defense | Any decision flip, % |
|---|---|---|---|---:|
| 3rd & 5 · own 35 | Shipped posterior | 51.19 [48.07, 53.01] | short 100.0% / prevent 100.0% | 63.88 |
| 3rd & 5 · own 35 | Prevent removed | 52.16 [50.75, 53.56] | short 100.0% / man 100.0% | 0.33 |
| 3rd & 5 · own 35 | Prevent at 5th percentile | 47.37 [47.37, 47.37] | short 100.0% / prevent 100.0% | 0.00 |
| 3rd & 5 · own 35 | Prevent at 95th percentile | 52.16 [50.75, 53.56] | short 100.0% / man 100.0% | 0.33 |
| 3rd & 5 · own 35 | De-attenuation bound | 49.31 [45.70, 51.58] | screen 17.7%, short 82.3% / prevent 65.2%, man 34.8% | 82.70 |
| 3rd & 10 · midfield | Shipped posterior | 27.64 [25.36, 28.93] | deep 100.0% / prevent 100.0% | 77.10 |
| 3rd & 10 · midfield | Prevent removed | 28.07 [26.99, 29.16] | short 9.7%, deep 90.3% / aggressive 66.3%, man 33.7% | 93.97 |
| 3rd & 10 · midfield | Prevent at 5th percentile | 24.60 [24.60, 24.60] | deep 100.0% / prevent 100.0% | 0.00 |
| 3rd & 10 · midfield | Prevent at 95th percentile | 28.07 [26.99, 29.16] | short 9.7%, deep 90.3% / aggressive 66.3%, man 33.7% | 93.97 |
| 3rd & 10 · midfield | De-attenuation bound | 27.04 [23.85, 28.51] | deep 100.0% / prevent 100.0% | 84.60 |
| 2nd & goal · opponent 8 | Shipped posterior | 25.02 [22.19, 27.81] | short 100.0% / prevent 100.0% | 75.67 |
| 2nd & goal · opponent 8 | Prevent removed | 25.70 [23.28, 28.36] | short 100.0% / man 100.0% | 12.55 |
| 2nd & goal · opponent 8 | Prevent at 5th percentile | 21.61 [21.61, 21.61] | short 100.0% / prevent 100.0% | 0.33 |
| 2nd & goal · opponent 8 | Prevent at 95th percentile | 25.70 [23.28, 28.36] | short 100.0% / man 100.0% | 13.08 |
| 2nd & goal · opponent 8 | De-attenuation bound | 23.63 [20.50, 26.64] | screen 2.0%, short 98.0% / prevent 61.2%, man 38.8% | 80.88 |
| Two-minute chunk · own 25 | Shipped posterior | 22.57 [20.48, 23.60] | deep 100.0% / zone 100.0% | 37.62 |
| Two-minute chunk · own 25 | Prevent removed | 22.80 [21.87, 23.74] | deep 100.0% / zone 100.0% | 11.80 |
| Two-minute chunk · own 25 | Prevent at 5th percentile | 20.48 [20.48, 20.48] | deep 100.0% / prevent 100.0% | 0.03 |
| Two-minute chunk · own 25 | Prevent at 95th percentile | 22.80 [21.87, 23.74] | deep 100.0% / zone 100.0% | 11.80 |
| Two-minute chunk · own 25 | De-attenuation bound | 21.41 [18.35, 22.86] | deep 100.0% / zone 100.0% | 37.62 |

## Figures and limitations

`values.png` / `values.pdf`: value medians and 90% CrIs, every sensitivity scenario. `mixtures_<scenario>.png` / `.pdf`: four states × both players, for each of the five scenarios. The histograms retain boundary atoms at zero and one; width denotes posterior probability mass on a shared scale. PNGs are 240 dpi; PDFs preserve vector graphics. All strategy-weight intervals, support probabilities and flip rates for every scenario are in `results.json`. Weight intervals are marginal: their medians need not sum to one. The omitted Prevent action in the removal scenario is displayed at zero weight.

The kernel ignores down, distance, clock and score by design; the rules supply the line to gain and field geometry, not state-specific learned behavior. Prevent is sparse and relies on pooling; posterior intervals omit label uncertainty, structural misspecification and causal identification. Offensive depth and sack/scramble labels use outcomes. These games optimize conditional one-play probabilities rather than learning what would happen after intervening on real coaching calls. They omit penalties, future downs, possession value, timeouts, score and opponent adaptation. The fixed labels and sensitivity choices can dominate parameter uncertainty; the figures should be presented with those limits on an academic poster.
