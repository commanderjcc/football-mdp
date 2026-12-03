# Probabilistic play-call labels for 2021–2024 (issue #22, option 2)

The [matchup and provider audit](matchup-provider-audit.md) updates the joint validation and 2023–2024 defense inputs. The results below record the original marginal-imputation run.

> **2026-12-02** · This change collapsed the five offensive actions to `run`, `screen`, `short_pass`, and `long_pass` (deep pass). Legacy five-class models yield `p_run` by summing `p_interior_run` and `p_outside_run`. Current BDB exports use `run` for fitting and retain nullable `run_direction` and `run_design` as research attributes. The recorded design and results below use the original five classes. [PR #53](https://github.com/commanderjcc/test-football-model/pull/53)

Every-season nflverse and FTN fields estimate the BDB defensive action well and the offensive action partly. On held-out 2022 weeks 7–9, the defensive model with FTN scores 0.353 log loss against 0.958 for the base rate, with 85.8% accuracy. The offensive model with FTN scores 0.620 against 1.510, with 63.6% accuracy. All four applied models pass the [protocol's](protocol.md) decision rule. All 138,808 clean snaps in 1,139 games from 2021–2024 now carry a probability for each action.

Two caveats limit what the offensive labels mean:

- Most of the offensive gain is run vs pass, which the dropback flag already gives. Without FTN (the 2021 model), the offense beats a run/pass-aware base rate by only 0.04 nats.
- On runs, no every-season field that excludes the outcome separates interior from outside. Imputed run direction is no better than the development share.

## Labels and rows

Labels come from running the open label branches in temporary checkouts, not from merged code. The checkouts were the defense at PR #23 head `6efea521c979e55c338df1efc67d5f3200dbbb52` and the offense at PR #24 head `fd81feb217808c95a2482853cd31ba199a9b0d32`. The defensive export reproduces PR #23's committed action counts exactly. [Export script](../../scripts/mdp_optimized/export_bdb_playcall_labels.py)

| Side | BDB plays | Unknown label | Not a clean nflverse snap | Development rows (94 games) | Holdout rows (42 games) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Defense | 15,573 | 470 | 47 | 10,376 | 4,680 |
| Offense | 15,523 | 104 | 0 | 10,675 | 4,744 |

## Inputs and leakage

The applied models use game state, the dropback flag, personnel, formation, box counts, NGS rushers, NGS man/zone and coverage type, and FTN design flags (`design_ftn`, or `design` without FTN for 2021). They exclude every field that records the play's result. Those are sacks, scrambles, pass attempts, pass length, air yards, run location or gap, and the targeted route, which exists only when a ball was thrown. A transition model predicts these outcomes from the actions. Imputing the actions from the outcomes would make the actions look more predictive than they are. The `outcome_ftn` tier adds those fields as a diagnostic only. [Reasoning](protocol.md#which-inputs-a-transition-model-can-accept)

The BDB labels leak outcome information too. Run direction is where the runner went. Pass depth is receiver depth when the ball crosses the line, or at the sack or scramble. RPOs are labeled by what happened. Rushers and PFF man/zone are charted after the snap. Excluding the outcome fields keeps the imputer from copying that leakage directly. A transition model trained on BDB labels or on these probabilities still inherits whatever outcome information the label definitions carry.

## Holdout (weeks 7–9, scored once)

Intervals resample the 42 holdout games (2,000 replicates). The base rate is the development action share. ECE is the top-label expected calibration error over 10 bins.

| Side | Tier | Log loss | Base rate | Improvement (95% interval) | Accuracy | Base rate | Brier | ECE | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Defense | `design` | 0.376 | 0.958 | 0.582 (0.555 to 0.609) | 85.9% | 47.1% | 0.210 | 0.016 | Accepted, 2021 |
| Defense | `design_ftn` | **0.353** | 0.958 | 0.605 (0.578 to 0.632) | 85.8% | 47.1% | 0.199 | 0.013 | Accepted, 2022–2024 |
| Defense | `outcome_ftn` | 0.355 | 0.958 | 0.603 (0.577 to 0.629) | 85.5% | 47.1% | 0.200 | 0.016 | Diagnostic |
| Offense | `design` | 0.794 | 1.510 | 0.716 (0.702 to 0.730) | 57.7% | 30.7% | 0.516 | 0.034 | Accepted, 2021 |
| Offense | `design_ftn` | **0.620** | 1.510 | 0.891 (0.872 to 0.910) | 63.6% | 30.7% | 0.437 | 0.032 | Accepted, 2022–2024 |
| Offense | `outcome_ftn` | 0.565 | 1.510 | 0.945 (0.925 to 0.965) | 70.6% | 30.7% | 0.389 | 0.033 | Diagnostic |

Predicted holdout shares match observed shares within 1.2 points for every action on both sides. The offensive models are slightly overconfident between 0.6 and 0.9 confidence, with accuracy 4 to 9 points below confidence there. [Reliability tables](results.json)

Outcome fields add nothing on defense (0.355 vs 0.353). On offense they cut log loss from 0.620 to 0.565. That gap measures how much the offensive labels depend on the play's result.

### Against a run/pass-aware base rate (added after scoring)

The pre-written base rate ignores the dropback flag, which every season has. After scoring, a second, descriptive baseline was added: the development action shares within dropbacks and within other snaps. It does not change the decision.

| Side | Tier | Log loss vs run/pass base rate | Improvement (95% interval) | Accuracy vs run/pass base rate |
| --- | --- | ---: | ---: | ---: |
| Defense | `design` | 0.376 vs 0.935 | 0.559 (0.533 to 0.586) | 85.9% vs 54.5% |
| Defense | `design_ftn` | 0.353 vs 0.935 | 0.582 (0.557 to 0.608) | 85.8% vs 54.5% |
| Offense | `design` | 0.794 vs 0.833 | 0.040 (0.029 to 0.051) | 57.7% vs 54.3% |
| Offense | `design_ftn` | 0.620 vs 0.833 | 0.213 (0.195 to 0.233) | 63.6% vs 54.3% |

By observed outcome, log loss for model vs run/pass base rate:

| Holdout outcome | Plays (def / off) | Defense `design_ftn` | Offense `design` | Offense `design_ftn` | Offense `outcome_ftn` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Run | 1,885 / 1,933 | 0.517 vs 0.860 | 0.698 vs 0.680 | 0.697 vs 0.680 | 0.655 vs 0.680 |
| Throw | 2,481 / 2,502 | 0.218 vs 0.981 | 0.889 vs 0.961 | 0.559 vs 0.961 | 0.491 vs 0.961 |
| Sack | 182 / 177 | 0.436 vs 0.994 | 0.675 vs 0.799 | 0.665 vs 0.799 | 0.658 vs 0.799 |
| Scramble | 132 / 132 | 0.434 vs 1.068 | 0.561 vs 0.704 | 0.569 vs 0.704 | 0.536 vs 0.704 |

- **Defense:** the gain is real on every outcome. Box count against offensive blockers, NGS rushers and NGS man/zone carry most of the BDB definition.
- **Offensive runs:** interior vs outside is not identified by design inputs. Only the realized run gap (an outcome field) helps.
- **Offensive dropbacks:** FTN's screen and play-action flags drive the gain. Without FTN, short vs long is barely better than the base rate.

## 2021–2024 coverage and action mix

Every clean snap gets probabilities because missing inputs are allowed. Personnel, formation and box count are present on at least 97% of snaps in every season. NGS man/zone and coverage type cover 89–90% of dropbacks in 2021–2022 and all of them in 2023–2024. NGS rushers cover dropbacks in every season. FTN covers every snap in 2022–2024 and none in 2021. [Availability by field](results.json)

| Season | Games (regular) | Clean snaps | Model | NGS man share of dropbacks | NGS `PREVENT` dropbacks |
| --- | ---: | ---: | --- | ---: | ---: |
| 2021 | 285 (272) | 34,968 | `design` | 30.2% | 80 |
| 2022 | 284 (271) | 34,712 | `design_ftn` | 28.7% | 84 |
| 2023 | 285 (272) | 34,874 | `design_ftn` | 41.5% | none charted |
| 2024 | 285 (272) | 34,254 | `design_ftn` | 48.3% | none charted |

Mean predicted probability of each action, compared with the labeled BDB mix (2022 weeks 1–9):

| Source | Aggressive | Balanced man | Balanced zone | Prevent | Interior run | Outside run | Screen | Short pass | Long pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BDB labels | 46.1% | 9.9% | 43.7% | 0.3% | 23.0% | 16.3% | 5.6% | 32.4% | 22.7% |
| 2021 | 46.8% | 10.4% | 42.6% | 0.2% | 22.6% | 15.9% | 5.4% | 32.9% | 23.2% |
| 2022 | 46.4% | 10.1% | 43.3% | 0.2% | 23.3% | 16.3% | 5.2% | 32.5% | 22.7% |
| 2023 | 44.5% | 15.3% | 40.2% | 0.1% | 22.9% | 15.7% | 6.1% | 33.9% | 21.4% |
| 2024 | 39.4% | 17.7% | 42.8% | 0.1% | 23.5% | 16.0% | 5.4% | 33.4% | 21.7% |

No season crosses the protocol's 10-point shift flag. The largest gaps are 2024 aggressive (−6.7 points) and balanced man (+7.8). The offensive mix is stable across seasons.

The defensive drift follows NGS more than football:

- NGS charts man coverage on 29% of 2022 dropbacks but 42% in 2023 and 48% in 2024. It also stopped using a `PREVENT` type and added `COMBO`, `COVER_9` and `BLOWN`, which this model treats as missing.
- The 2024 mean box is 6.10 defenders, against 6.36 in 2022, so fewer heavy boxes push runs from aggressive toward balanced zone.

Part of the 2023–2024 man/zone shift may be real play calling, and part a change in how NGS charts coverage. This study cannot separate the two. Prevent is effectively undetectable after 2022. Treat 2023–2024 man/zone probabilities as provider-dependent until a labeled season after 2022 can check them.

## Decision

- Use `design_ftn` probabilities for 2022–2024 and `design` for 2021 as soft defensive labels. They are well calibrated and much better than either base rate.
- Use offensive probabilities for run vs pass and, with FTN, for screen and pass depth. Do not rely on imputed interior vs outside run direction outside the BDB games. It is close to the base rate. A transition model should pool the two run actions or keep their split as a prior.
- Never use `outcome_ftn` to label training data for a transition model.

## Other options from #22

1. **Split the model.** Fit the action-dependent part of the transition model only on the 136 BDB games, and the context parts (strength, field position, stadium, weather) on all 1,139 games. Combine them, for example as action effects layered on a context baseline. This needs no imputation and adds no imputation error. Action effects then rest on about 15k plays, and interactions between actions and context cannot be estimated beyond what those plays support. The 25 action pairs need pooling decided up front, for example by run/pass family or by shrinking pairs toward their marginal effects.
2. **Impute (this study).** It adds every season to the action-dependent fit at the cost of label noise. Option 1 remains the check: action effects estimated from BDB labels and from imputed labels should agree.
3. **More public BDB releases.** The 2023 Big Data Bowl covers 2021 weeks 1–8 dropbacks with PFF coverage, pass-rush and blocking roles and tracking. That could add about 120 labeled games for the defensive actions and for pass depth on dropbacks. It has no runs, so run actions and run defenses would stay unlabeled there. Its PFF coverage and rusher roles would also have to be mapped onto these action definitions. It is not implemented here.

## Limits

- One season's first nine weeks train every model, and 42 games test them.
- The two sides are imputed independently. Multiplying their probabilities ignores correlated errors within a play.
- Plays with unknown BDB labels are excluded, so training rows are not a random sample of snaps.
- The NGS provider shift after 2022 is untested against labels.

## Reproduce

Run the commands below from the PR #30 merge (`4e8be30`) to reproduce the historical five-action report. To produce four-action probabilities from current `main`, export offense with `--checkout .` in the current environment and write the new JSON to a local path such as `data/playcall-imputation/results.json`. The current reporting script also accepts existing five-action label exports.

Copy the inputs into the Git-ignored `data/playcall-imputation/raw/` directory:

- the PR #16 pinned BDB files and tracking in `bdb/`;
- nflverse play-by-play and participation 2021–2024 in `nflverse/`;
- FTN 2022–2024 in `ftn/`.

[Input hashes](results.json) Then export the labels from temporary checkouts and run the study:

```sh
git worktree add --detach /tmp/label-def 6efea521c979e55c338df1efc67d5f3200dbbb52
git worktree add --detach /tmp/label-off fd81feb217808c95a2482853cd31ba199a9b0d32
R=data/playcall-imputation
mkdir -p /tmp/nfl22 && ln -sf "$PWD/$R"/raw/nflverse/{play_by_play,pbp_participation}_2022.parquet /tmp/nfl22/
uv run --locked --project /tmp/label-def python scripts/mdp_optimized/export_bdb_playcall_labels.py defense \
  --checkout /tmp/label-def --bdb-root $R/raw/bdb --nflverse-root /tmp/nfl22 --output $R/labels/defense.parquet
uv run --locked --project /tmp/label-off python scripts/mdp_optimized/export_bdb_playcall_labels.py offense \
  --checkout /tmp/label-off --bdb-root $R/raw/bdb --output $R/labels/offense.parquet
uv run --locked python scripts/mdp_optimized/report_playcall_imputation.py --labels $R/labels \
  --nflverse-root $R/raw/nflverse --ftn-root $R/raw/ftn \
  --output reports/playcall-imputation/results.json --local-predictions $R/predictions.parquet
git worktree remove /tmp/label-def && git worktree remove /tmp/label-off
```

The study takes about three minutes on four cores. Per-play labels and probabilities stay in `data/`. BDB data is subject to the NFL/Kaggle competition terms. FTN data is CC BY-SA 4.0, via nflverse.
