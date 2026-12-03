# Play-call matchup calibration and NGS coverage change

## Joint calibration (#34)

We fitted the existing FTN design tiers on 2022 Big Data Bowl weeks 1–6 and scored weeks 7–9. Scoring required a clean snap, an FTN match, and known labels from both BDB exports. There were 10,340 eligible development plays and 4,615 holdout plays across 42 games. Offense uses the four-action FTN and tracking export. Defense combines PFF coverage with rush and box evidence. Charted PFF Prevent remains the comparison label for this audit.

The product of the two marginals is the baseline. For each of the 16 cells, the correction multiplies the product by (development observed count + 20) / (development expected count + 20), then renormalizes each play. Expected counts come from five game-grouped development folds scored by models fitted outside each fold. Iteration selection and the correction use only development weeks. Confidence intervals use 2,000 whole-game resamples of the holdout with seed 22. The fits and correction stay fixed during resampling.

| 2022 holdout model | Joint log loss, nats/play (95% CI) | Improvement over product (95% CI) |
| --- | ---: | ---: |
| Product | 0.68837 [0.65454, 0.72460] | — |
| Reweighted product | 0.68765 [0.65422, 0.72386] | +0.00072 [+0.00005, +0.00129] |
| Product with NGS coverage omitted from defense | 0.76868 [0.73058, 0.80927] | -0.08032 [-0.09411, -0.06694] |

The correction gave a small improvement of 0.00072 nats/play on this cohort. The report emits the fitted weights for the 2022 FTN product. Transfer to a provider-adjusted model or to the situational Prevent definition requires a separate fit and check. Joint label calibration is also distinct from held-out outcome calibration, which remains part of kernel fitting. The charted cohort may exclude plays systematically, and FTN indicators used by the input tier also inform some reference labels.

The table gives observed counts, expected counts (sums of probabilities), and game-bootstrap intervals. Charted Prevent runs have zero observations in this holdout. Their probability remains uncertain.

| Offense | Defense | Observed (95% CI) | Product (95% CI) | Reweighted (95% CI) | Coverage omitted (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: |
| run | prevent | 0 [0, 0] | 0.2 [0.1, 0.2] | 0.1 [0.1, 0.2] | 0.2 [0.1, 0.2] |
| run | aggressive | 1137 [1034, 1239] | 1099.6 [1007.6, 1189.7] | 1101.2 [1009.2, 1191.3] | 1100.9 [1008.8, 1191.1] |
| run | balanced_man | 130 [100, 161] | 121.1 [109.0, 132.9] | 121.6 [109.4, 133.4] | 121.1 [108.8, 132.6] |
| run | balanced_zone | 618 [552, 684] | 667.5 [610.5, 723.1] | 665.4 [608.6, 720.8] | 666.2 [610.3, 721.4] |
| screen | prevent | 2 [0, 5] | 1.3 [0.0, 3.3] | 1.3 [0.0, 3.3] | 0.7 [0.0, 2.1] |
| screen | aggressive | 111 [91, 134] | 106.5 [87.7, 127.1] | 107.2 [88.3, 127.9] | 106.4 [87.3, 127.3] |
| screen | balanced_man | 17 [10, 24] | 20.6 [15.1, 26.4] | 20.1 [14.7, 25.9] | 20.5 [16.3, 25.1] |
| screen | balanced_zone | 141 [115, 169] | 143.1 [118.2, 171.0] | 142.9 [118.1, 170.7] | 143.9 [119.9, 169.4] |
| short_pass | prevent | 5 [1, 10] | 2.4 [0.7, 4.5] | 2.2 [0.6, 4.1] | 2.1 [0.8, 3.5] |
| short_pass | aggressive | 580 [517, 651] | 601.7 [550.7, 656.8] | 604.6 [553.4, 660.1] | 601.1 [550.5, 656.6] |
| short_pass | balanced_man | 176 [136, 217] | 172.0 [147.6, 197.6] | 180.1 [154.7, 206.9] | 183.0 [164.4, 202.7] |
| short_pass | balanced_zone | 644 [578, 712] | 668.6 [614.7, 723.7] | 657.8 [604.8, 712.2] | 658.6 [604.5, 714.8] |
| long_pass | prevent | 11 [4, 20] | 4.8 [1.0, 9.9] | 5.2 [1.1, 10.7] | 3.0 [1.2, 5.1] |
| long_pass | aggressive | 350 [311, 392] | 349.5 [317.8, 387.0] | 346.3 [314.9, 383.5] | 349.5 [317.8, 387.0] |
| long_pass | balanced_man | 96 [72, 124] | 107.0 [91.9, 122.7] | 99.7 [85.6, 114.4] | 131.6 [118.5, 146.2] |
| long_pass | balanced_zone | 597 [530, 666] | 549.0 [502.9, 597.0] | 559.2 [512.3, 608.0] | 526.2 [483.7, 571.4] |

## NGS provider change (#35)

Among charted dropbacks, NGS man share rose from 28.7% in 2022 to 41.5% in 2023 and 48.3% in 2024. The PREVENT category went from 84 dropbacks in 2022 to zero in both later seasons. A single pre-change labeled cohort cannot identify how much of the shift comes from provider taxonomy or changes in play calling.

Use a separate defensive FTN fit for 2023–2024, trained on the 2022 development cohort with both NGS coverage fields removed at training and inference. Keep personnel, box, rush and FTN inputs. On the pre-change defensive holdout, omission raised log loss from 0.353 to 0.434. The coverage-omitted fit clears the existing gate with 0.016 top-label ECE and a 95% game-bootstrap improvement of [0.500, 0.547] against the base rate. This measures the cost of discarding the fields in 2022. Independent 2023–2024 charting is required to measure transfer accuracy.

Exported defensive probabilities use the portable [situational Prevent rule](../../docs/prevent-definition.md) in every season. If the rule calls Prevent, its probability is one. If the rule rules it out, the other three probabilities are renormalized. If the rule lacks enough evidence, the defensive probabilities are missing. The holdout log losses above score the raw fits against the historical PFF targets, before applying this rule.

Season totals sum the matchup product over plays with both probability vectors available. These are estimated masses. The reporter emits all 16 cells by season and a 2023–2024 comparison using the old defense inputs with the same Prevent rule.

| Season | Unknown defense | Prevent | Aggressive | Balanced man | Balanced zone | Balanced man with old defense inputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 7 | 279.0 | 16,358.7 | 3,590.7 | 14,732.5 | — |
| 2022 | 5 | 265.0 | 16,105.2 | 3,469.8 | 14,867.0 | — |
| 2023 | 7 | 280.0 | 15,450.8 | 4,114.7 | 15,021.5 | 5,269.9 |
| 2024 | 46 | 265.0 | 13,422.6 | 4,306.8 | 16,213.6 | 5,995.3 |

## Replay

The BDB label exports were built from main at `9a64480` using the existing [label exporter](../../scripts/mdp_optimized/export_bdb_playcall_labels.py). The offense export used an explicit nflverse player crosswalk with SHA-256 `ee12c12e17fdfceee85aeacf0131caf294fb58b1c2b2cadb9d491ebebbb08f6d`. Start with the BDB and FTN files listed in the [input manifest](../offensive-actions/inputs.json). The BDB input directory also needs the archived 2022 PBP parquet and the 2022 FTN parquet under their manifest filenames.

```bash
uv run python scripts/mdp_optimized/export_bdb_playcall_labels.py offense \
    --checkout . --bdb-root "$BDB_ROOT" --player-crosswalk "$PLAYER_CROSSWALK" \
    --output data/defense-audit/labels/offense.parquet
uv run python scripts/mdp_optimized/export_bdb_playcall_labels.py defense \
    --checkout . --bdb-root "$BDB_ROOT" --nflverse-root "$NFLVERSE_ROOT" \
    --output data/defense-audit/labels/defense.parquet
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 uv run python scripts/mdp_optimized/report_playcall_imputation.py \
    --labels data/defense-audit/labels --nflverse-root "$NFLVERSE_ROOT" --ftn-root "$FTN_ROOT" \
    --output data/defense-audit/results.json
```

The results JSON records the input digests, per-cell intervals and learned weights. Per-play data stays under `data/`.
