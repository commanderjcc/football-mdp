# Short versus deep pass-call results

**No candidate identifies called pass depth reliably enough for MDP
transition training.** Receiver tracking predicts the depth of selected
throws under one plausible FTN code interpretation. The apparent
short/deep outcome separation varies substantially with the definition
and the allocation of plays without an observed target.

## Findings

- **The read codes matter.** In the 2022 BDB holdout, 665 throws labeled
  long by #16 went short. Under the code-1 interpretation, checkdowns and
  code-2 throws account for 328 of those disagreements (49.3%) and 34.6%
  of measured short throws overall. The dictionary interpretation puts
  429 disagreements (64.5%) in checkdowns and code-1 throws, but those
  codes account for 74.3% of measured short throws. Checkdowns alone
  account for 217 disagreements (32.6%). The disagreements are enriched
  for checkdowns, late reads under the code-1 interpretation and
  scramble drills. They do not establish that the underlying calls
  were deep.
- **Tracking helps predict the proxy under the code-1 interpretation.**
  For the 15-yard target, legacy continuous depth had AUC 0.770 on code-1
  anchors. Only 16 DES anchors survived the screen/RPO exclusions and
  had legacy depth. At 1.0 s, the new classifier scored 0.751 AUC on
  1,201 code-1-or-DES anchors and improved log loss by 0.066 nats per
  play over its matched portable control (95% game-bootstrap interval
  0.046 to 0.087). At 20 yards the improvement was 0.028 (0.013 to
  0.044). Under the dictionary mapping, the 15-yard tracking classifier
  scored 0.323 AUC on 35 anchors and lost to development prevalence by
  0.357 nats per play. The portable 15-yard code-1 classifier scored
  0.599–0.650 AUC across the four season holdouts. None of the
  dictionary-mapped portable scores showed a reliable gain over
  prevalence.
- **Later landmarks change the sample.** The 1.0 s landmark covered
  2,124 of 2,146 held-out throws, 160 of 180 sacks and none of 126
  scrambles. The 2.5 s landmark covered 1,244 throws. Deep prevalence
  among the scored 15-yard code-1-or-DES anchors went from 26.8% at
  1.0 s to 48.1% at 2.5 s. The classifiers receive no outcome time
  or explicit missingness indicator. Eligibility and fallback still
  depend on the endpoint and on full-play BDB route charting, whose
  availability and route names can reflect what happened after the
  landmark. The matched controls compare on the same surviving rows.
- **The four definitions materially change the outcome estimates.**
  On the same 2,093 BDB throws at the 15-yard cut under the code-1
  scenario, the deep-minus-short mean gain is 5.75 yards for realized
  air yards, 3.24 for the anchor hybrid, 0.76 for tracking with fallback
  and 1.64 for #16. The clock-stop gaps are 19.9, 12.4, 2.1 and 11.0
  percentage points, respectively. The clock-stop measure is a proxy
  from the event flags in the protocol. It omits failed fourth downs,
  timeouts and period expiry and includes out-of-bounds ready-for-play
  restarts. On all 2,452 dropbacks, switching the numeric read mapping
  reduces the tracking definition's estimated deep share from 27.2%
  to 9.2%.
- **The nonthrow rates are sensitive to allocation.** At 15 yards with
  tracking and portable fallback under the code-1 interpretation, the
  plug-in sack rate is 8.2% (6.7–9.8%) for deep and 7.0% (5.8–8.2%)
  for short. Scramble rates are 4.8% (3.7–5.8%) and 5.3% (4.2–6.4%).
  Halving or doubling deep odds on nonthrows gives deep sack rates of
  5.5% and 11.2%, reversing which call appears to take more sacks.
  The game bootstrap measures sampling uncertainty conditional on the
  fit and allocation. Even a calibrated pre-outcome probability can
  flatten a real depth–outcome relationship. The weighted rates
  estimate the latent rates only under assumptions such as conditional
  independence of intended depth and outcome given the features, or
  with calibrated posterior weights that account for the outcomes.
  The throw anchors cannot validate either assumption for nonthrows.

The study follows the [frozen protocol](protocol.md) in commit
`6664bf2`. Independent review caught an implementation discrepancy in
the endpoint rule. The tables below are the rerun after enforcing the
frozen exclusion for ambiguous endpoints. This reduced 1.0 s sack
coverage from 170 to 160 and left the throw cohorts and anchor scores
unchanged. The BDB sack cohort excludes screens and RPOs, so its 180
held-out sacks differ from the broader 188-sack figure in #16.

## Reproduction

Use the repository's locked environment and the archived input hashes
below. Get the 2025 FTN file from its [nflverse release](https://github.com/nflverse/nflverse-data/releases/download/ftn_charting/ftn_charting_2025.parquet).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/mdp_optimized/audit_pass_depth.py \
  --bdb-root "$BDB_ROOT" --pbp-root "$PBP_ROOT" --ftn-root "$FTN_ROOT" \
  --ftn-2025 data/pass-depth/ftn_charting_2025.parquet \
  --predictions-dir data/pass-depth/predictions
```

The command prints the aggregate tables below. The optional local export
applies each portable fit to all 71,332 eligible 2022–2025 regular-season
dropbacks and the BDB fits to 8,102 eligible BDB dropbacks, with a
development, holdout or unscored split tag. Weeks after week 9 are
unscored application. The BDB export distinguishes direct tracking
predictions from portable fallback. All play-level inputs and exports
stay under ignored data paths.

Charting credit goes to FTN Data via nflverse. FTN-derived aggregates
here are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Tracking is from [NFL Big Data Bowl 2025](https://www.kaggle.com/competitions/nfl-big-data-bowl-2025).

## FTN read coding and the #16 disagreements

| Season | Raw code | Clean rows | Named targets | Runs | Sacks |
| --- | --- | --- | --- | --- | --- |
| 2022 | 1 | 1414 | 1399 | 0 | 0 |
| 2022 | 2 | 373 | 368 | 0 | 0 |
| 2022 | CHK | 389 | 382 | 0 | 0 |
| 2022 | DES | 263 | 258 | 0 | 0 |
| 2022 | SD | 209 | 156 | 0 | 1 |
| 2022 | blank | 2429 | 32 | 2034 | 206 |
| 2023 | 0 | 2359 | 24 | 1993 | 181 |
| 2023 | 1 | 1459 | 1448 | 0 | 0 |
| 2023 | 2 | 359 | 354 | 0 | 0 |
| 2023 | CHK | 457 | 446 | 0 | 0 |
| 2023 | DES | 329 | 320 | 0 | 2 |
| 2023 | SD | 317 | 181 | 0 | 39 |
| 2024 | 0 | 2746 | 101 | 2245 | 222 |
| 2024 | 1 | 1595 | 1583 | 0 | 0 |
| 2024 | 2 | 227 | 223 | 0 | 0 |
| 2024 | CHK | 400 | 391 | 0 | 0 |
| 2024 | DES | 289 | 276 | 0 | 0 |
| 2024 | SD | 279 | 200 | 0 | 0 |
| 2025 | 0 | 2182 | 9 | 1909 | 217 |
| 2025 | 1 | 1488 | 1480 | 0 | 0 |
| 2025 | 2 | 341 | 334 | 0 | 0 |
| 2025 | CHK | 343 | 340 | 0 | 0 |
| 2025 | DES | 276 | 267 | 0 | 0 |
| 2025 | SD | 355 | 175 | 0 | 10 |

Legacy-long disagreements within measured, non-screen/non-RPO realized-short throws. The nflverse pass-length reference matches the earlier study.

| Split | Read code | Realized short | Legacy long | Share |
| --- | --- | --- | --- | --- |
| Development | 1 | 2068 | 479 | 23.2% |
| Development | 2 | 764 | 317 | 41.5% |
| Development | CHK | 810 | 430 | 53.1% |
| Development | DES | 48 | 1 | 2.1% |
| Development | SD | 250 | 176 | 70.4% |
| Development | blank | 111 | 62 | 55.9% |
| Development | CHK + 2 (code 1 scenario) | 1574 | 747 | 38.9% of short / 51.0% of disagreements |
| Development | CHK + 1 (dictionary) | 2878 | 909 | 71.0% of short / 62.0% of disagreements |
| Holdout | 1 | 906 | 212 | 23.4% |
| Holdout | 2 | 239 | 111 | 46.4% |
| Holdout | CHK | 342 | 217 | 63.5% |
| Holdout | DES | 14 | 0 | 0.0% |
| Holdout | SD | 138 | 105 | 76.1% |
| Holdout | blank | 41 | 20 | 48.8% |
| Holdout | CHK + 2 (code 1 scenario) | 581 | 328 | 34.6% of short / 49.3% of disagreements |
| Holdout | CHK + 1 (dictionary) | 1248 | 429 | 74.3% of short / 64.5% of disagreements |

Held-out throw-depth agreement within FTN anchor strata, on rows with legacy depth. The final column is the Spearman correlation with continuous air yards.

| Scenario | Read | Cut | N | Realized deep | Agreement | AUC | Spearman ρ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| code_1 | 1 | 15 | 1174 | 26.1% | 73.2% | 0.770 | 0.513 |
| code_1 | 1 | 20 | 1174 | 14.7% | 72.5% | 0.779 | 0.513 |
| code_1 | DES | 15 | 16 | 12.5% | 87.5% | 0.964 | 0.646 |
| code_1 | DES | 20 | 16 | 6.2% | 93.8% | 0.867 | 0.646 |
| dictionary | DES | 15 | 16 | 12.5% | 87.5% | 0.964 | 0.646 |
| dictionary | DES | 20 | 16 | 6.2% | 93.8% | 0.867 | 0.646 |
| dictionary | blank | 15 | 24 | 4.2% | 54.2% | 0.435 | -0.035 |
| dictionary | blank | 20 | 24 | 0.0% | 58.3% | — | -0.035 |

## Cohort and tracking coverage

| Season | Holdout dropbacks before screen/RPO filter | Unjoined FTN | Screen or RPO | Portable cohort | Training cohort |
| --- | --- | --- | --- | --- | --- |
| 2022 | 3043 | 0 | 378 | 2665 | 6201 |
| 2023 | 3287 | 0 | 420 | 2867 | 6257 |
| 2024 | 3291 | 0 | 283 | 3008 | 5966 |
| 2025 | 3076 | 0 | 307 | 2769 | 6161 |

| Split | Outcome | Total | Legacy | 1.0 s | 1.5 s | 2.0 s | 2.5 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Development | sack | 386 | 364 | 342 | 342 | 342 | 332 |
| Development | scramble | 233 | 0 | 0 | 0 | 0 | 0 |
| Development | throw | 5031 | 5017 | 5008 | 4919 | 4202 | 2844 |
| Holdout | sack | 180 | 170 | 160 | 160 | 160 | 159 |
| Holdout | scramble | 126 | 0 | 0 | 0 | 0 | 0 |
| Holdout | throw | 2146 | 2093 | 2124 | 2087 | 1756 | 1244 |

The BDB holdout has 2,452 dropbacks in 42 games, including 0 without FTN.

## Held-out anchor prediction

Gains are reductions in log loss, with 95% game-bootstrap intervals. These scores measure realized throw-depth prediction on anchors.

| Scenario | Cut | Season | Anchor N | Observed deep | Mean p(deep) | Log loss | Brier | AUC | Gain vs prevalence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code_1 | 15 | 2022 | 1337 | 25.7% | 25.2% | 0.555 | 0.186 | 0.616 | 0.015 [0.004, 0.027] |
| code_1 | 15 | 2023 | 1428 | 27.1% | 26.1% | 0.564 | 0.190 | 0.626 | 0.020 [0.013, 0.028] |
| code_1 | 15 | 2024 | 1601 | 30.0% | 27.6% | 0.605 | 0.208 | 0.599 | 0.010 [-0.007, 0.023] |
| code_1 | 15 | 2025 | 1481 | 27.5% | 25.7% | 0.562 | 0.189 | 0.650 | 0.027 [0.017, 0.037] |
| code_1 | 20 | 2022 | 1337 | 14.7% | 14.4% | 0.409 | 0.124 | 0.608 | 0.009 [0.002, 0.017] |
| code_1 | 20 | 2023 | 1428 | 15.1% | 15.1% | 0.410 | 0.125 | 0.638 | 0.014 [0.007, 0.020] |
| code_1 | 20 | 2024 | 1601 | 17.1% | 15.4% | 0.450 | 0.140 | 0.595 | 0.008 [0.001, 0.016] |
| code_1 | 20 | 2025 | 1481 | 15.5% | 14.4% | 0.422 | 0.129 | 0.609 | 0.009 [0.002, 0.015] |
| dictionary | 15 | 2022 | 48 | 6.2% | 5.5% | 0.243 | 0.060 | 0.541 | -0.010 [-0.071, 0.038] |
| dictionary | 15 | 2023 | 60 | 6.7% | 5.7% | 0.277 | 0.067 | 0.446 | -0.032 [-0.082, 0.001] |
| dictionary | 15 | 2024 | 123 | 13.8% | 8.7% | 0.450 | 0.127 | 0.522 | -0.008 [-0.073, 0.014] |
| dictionary | 15 | 2025 | 43 | 4.7% | 5.8% | 0.199 | 0.048 | 0.585 | -0.009 [-0.052, 0.031] |
| dictionary | 20 | 2022 | 48 | 2.1% | 3.2% | 0.130 | 0.022 | 0.064 | -0.025 [-0.086, 0.006] |
| dictionary | 20 | 2023 | 60 | 3.3% | 3.6% | 0.150 | 0.033 | 0.517 | -0.004 [-0.030, 0.019] |
| dictionary | 20 | 2024 | 123 | 9.8% | 2.7% | 0.439 | 0.095 | 0.363 | -0.079 [-0.112, 0.008] |
| dictionary | 20 | 2025 | 43 | 4.7% | 4.1% | 0.216 | 0.049 | 0.512 | -0.026 [-0.071, 0.001] |

Tracking landmark scores use exactly the same held-out anchor rows as their portable controls. Unavailable scores indicate a single-class development cohort or no scored anchors.

| Scenario | Cut | Seconds | Train N | Anchor N | Observed deep | Mean p(deep) | Log loss | Brier | AUC | Gain vs prevalence | Gain vs portable control |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code_1 | 15 | 1.0 | 2708 | 1201 | 26.8% | 25.1% | 0.500 | 0.168 | 0.751 | 0.081 [0.062, 0.101] | 0.066 [0.046, 0.087] |
| code_1 | 15 | 1.5 | 2624 | 1166 | 27.5% | 26.1% | 0.508 | 0.171 | 0.746 | 0.080 [0.060, 0.101] | 0.067 [0.045, 0.089] |
| code_1 | 15 | 2.0 | 2038 | 880 | 35.6% | 33.1% | 0.589 | 0.203 | 0.703 | 0.062 [0.038, 0.086] | 0.055 [0.028, 0.081] |
| code_1 | 15 | 2.5 | 1109 | 499 | 48.1% | 47.4% | 0.633 | 0.221 | 0.700 | 0.060 [0.031, 0.088] | 0.045 [0.016, 0.073] |
| code_1 | 20 | 1.0 | 2708 | 1201 | 15.3% | 14.3% | 0.394 | 0.123 | 0.714 | 0.034 [0.019, 0.049] | 0.028 [0.013, 0.044] |
| code_1 | 20 | 1.5 | 2624 | 1166 | 15.7% | 14.9% | 0.401 | 0.126 | 0.711 | 0.033 [0.018, 0.049] | 0.028 [0.012, 0.043] |
| code_1 | 20 | 2.0 | 2038 | 880 | 20.3% | 19.0% | 0.480 | 0.156 | 0.677 | 0.025 [0.004, 0.045] | 0.021 [0.000, 0.041] |
| code_1 | 20 | 2.5 | 1109 | 499 | 27.7% | 27.9% | 0.562 | 0.191 | 0.678 | 0.028 [-0.005, 0.058] | 0.023 [-0.003, 0.048] |
| dictionary | 15 | 1.0 | 111 | 35 | 8.6% | 12.3% | 0.649 | 0.140 | 0.323 | -0.357 [-0.711, -0.069] | -0.119 [-0.352, 0.097] |
| dictionary | 15 | 1.5 | 97 | 33 | 9.1% | 11.5% | 0.643 | 0.137 | 0.378 | -0.338 [-0.775, -0.012] | -0.132 [-0.409, 0.100] |
| dictionary | 15 | 2.0 | 77 | 24 | 12.5% | 10.6% | 0.741 | 0.149 | 0.397 | -0.364 [-0.903, 0.035] | -0.056 [-0.435, 0.290] |
| dictionary | 15 | 2.5 | 57 | 19 | 15.8% | 13.9% | 0.608 | 0.146 | 0.542 | -0.171 [-0.531, 0.194] | 0.161 [-0.239, 0.774] |
| dictionary | 20 | 1.0 | 111 | 35 | 2.9% | 7.3% | 0.297 | 0.050 | 0.118 | -0.164 [-0.459, -0.003] | -0.066 [-0.178, 0.011] |
| dictionary | 20 | 1.5 | 97 | 33 | 3.0% | 7.1% | 0.277 | 0.050 | 0.156 | -0.136 [-0.436, 0.001] | -0.037 [-0.124, 0.020] |
| dictionary | 20 | 2.0 | 77 | 24 | 4.2% | 7.7% | 0.353 | 0.064 | 0.130 | -0.175 [-0.575, 0.016] | -0.043 [-0.164, 0.043] |
| dictionary | 20 | 2.5 | 57 | 19 | 5.3% | 6.1% | 0.249 | 0.065 | 0.667 | -0.043 [-0.128, 0.024] | 0.133 [-0.008, 0.414] |

## Probability assignment and outcome comparisons

Rate denominators include all assigned dropbacks. Assigned is the number of plays with a label or probability. Mass is the sum of the weights for the call. An outcome-triggered clock stop includes out of bounds and ready-for-play clock restarts.

### code_1, 15 yards

BDB holdout predictions by observed outcome or raw FTN read code.

| Group | N | Anchors | Tracking used | Portable | C. Tracking + fallback | B. Anchor + portable |
| --- | --- | --- | --- | --- | --- | --- |
| sack | 180 | 0 | 160 | 26.8% | 30.6% | 26.8% |
| scramble | 126 | 0 | 0 | 25.2% | 25.2% | 25.2% |
| throw 1 | 1199 | 1199 | 1190 | 25.2% | 25.0% | 26.9% |
| throw 2 | 329 | 0 | 326 | 25.6% | 27.8% | 25.6% |
| throw CHK | 341 | 0 | 340 | 27.8% | 33.0% | 27.8% |
| throw DES | 16 | 16 | 11 | 19.6% | 21.2% | 12.5% |
| throw SD | 150 | 0 | 147 | 26.8% | 28.1% | 26.8% |
| throw blank | 24 | 0 | 24 | 27.4% | 23.9% | 27.4% |
| throwaway | 87 | 0 | 86 | 25.8% | 29.4% | 25.8% |

BDB holdout, all eligible dropbacks.

| Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 2146 | 1655.0 | 6.060 | 68.2% | 30.0% | 0.0% | 0.0% | 1.8% | 52.4% |
| A. Realized | deep | 2146 | 491.0 | 11.297 | 43.4% | 52.1% | 0.0% | 0.0% | 4.5% | 73.1% |
| B. Anchor + portable | short | 2452 | 1799.9 | 5.596 | 58.2% | 27.4% | 7.3% | 5.2% | 1.9% | 49.8% |
| B. Anchor + portable | deep | 2452 | 652.1 | 8.197 | 45.3% | 39.8% | 7.4% | 4.9% | 2.7% | 61.0% |
| C. Tracking + fallback | short | 2452 | 1784.2 | 6.169 | 55.6% | 30.1% | 7.0% | 5.3% | 2.0% | 52.4% |
| C. Tracking + fallback | deep | 2452 | 667.8 | 6.606 | 52.5% | 32.2% | 8.2% | 4.8% | 2.4% | 53.6% |
| D. Legacy #16 | short | 2263 | 1233.0 | 5.753 | 65.0% | 26.2% | 6.9% | 0.0% | 1.9% | 48.0% |
| D. Legacy #16 | deep | 2263 | 1030.0 | 7.079 | 52.2% | 36.8% | 8.3% | 0.0% | 2.7% | 57.7% |

| Definition | Call | <−10 | −10:−6 | −5:−2 | −1 | 0 | 1 | 2 | 3 | 4 | 5:6 | 7:9 | 10:14 | 15:19 | 20:29 | 30:39 | 40:59 | 60+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 0.0% | 0.1% | 0.5% | 0.4% | 32.7% | 1.9% | 2.8% | 3.2% | 5.0% | 12.3% | 16.1% | 16.3% | 5.3% | 2.6% | 0.6% | 0.2% | 0.1% |
| A. Realized | deep | 0.0% | 0.0% | 0.0% | 0.0% | 56.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 14.1% | 18.7% | 5.1% | 4.7% | 0.8% |
| B. Anchor + portable | short | 0.6% | 4.6% | 1.8% | 0.6% | 30.4% | 1.9% | 2.5% | 3.1% | 4.6% | 11.0% | 14.1% | 14.1% | 5.7% | 3.5% | 0.7% | 0.5% | 0.2% |
| B. Anchor + portable | deep | 0.7% | 4.6% | 1.6% | 0.4% | 43.4% | 1.0% | 1.4% | 1.7% | 1.8% | 3.8% | 5.5% | 5.5% | 10.0% | 12.0% | 3.4% | 2.8% | 0.4% |
| C. Tracking + fallback | short | 0.6% | 4.3% | 1.8% | 0.6% | 33.3% | 1.8% | 2.3% | 2.9% | 4.1% | 9.8% | 12.2% | 11.9% | 6.6% | 5.3% | 1.3% | 1.0% | 0.2% |
| C. Tracking + fallback | deep | 0.7% | 5.5% | 1.7% | 0.4% | 35.5% | 1.2% | 2.0% | 2.4% | 3.2% | 7.3% | 10.8% | 11.4% | 7.3% | 7.1% | 1.8% | 1.4% | 0.3% |
| D. Legacy #16 | short | 0.8% | 4.4% | 1.8% | 0.7% | 29.1% | 2.0% | 2.0% | 3.2% | 5.4% | 12.1% | 14.0% | 11.5% | 6.7% | 4.8% | 1.2% | 0.1% | 0.1% |
| D. Legacy #16 | deep | 0.6% | 5.4% | 1.8% | 0.4% | 40.4% | 0.7% | 2.0% | 1.3% | 1.6% | 5.1% | 9.0% | 12.4% | 7.0% | 7.4% | 1.9% | 2.5% | 0.4% |

BDB holdout, common support across all definitions. Nonthrows are absent here by construction.

| Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 2093 | 1627.0 | 6.150 | 69.3% | 28.9% | 0.0% | 0.0% | 1.8% | 51.8% |
| A. Realized | deep | 2093 | 466.0 | 11.903 | 45.7% | 49.8% | 0.0% | 0.0% | 4.5% | 71.7% |
| B. Anchor + portable | short | 2093 | 1542.9 | 6.580 | 67.7% | 30.0% | 0.0% | 0.0% | 2.2% | 52.9% |
| B. Anchor + portable | deep | 2093 | 550.1 | 9.816 | 53.6% | 43.4% | 0.0% | 0.0% | 3.0% | 65.3% |
| C. Tracking + fallback | short | 2093 | 1527.3 | 7.226 | 64.8% | 32.9% | 0.0% | 0.0% | 2.3% | 55.6% |
| C. Tracking + fallback | deep | 2093 | 565.7 | 7.984 | 61.9% | 35.4% | 0.0% | 0.0% | 2.7% | 57.7% |
| D. Legacy #16 | short | 2093 | 1148.0 | 6.693 | 69.9% | 28.1% | 0.0% | 0.0% | 2.0% | 51.2% |
| D. Legacy #16 | deep | 2093 | 945.0 | 8.328 | 56.9% | 40.1% | 0.0% | 0.0% | 3.0% | 62.2% |

Sack and scramble allocation sensitivity on the BDB holdout, with 95% game-bootstrap intervals.

| Definition | Odds multiplier on nonthrows | Call | Sack rate | Scramble rate |
| --- | --- | --- | --- | --- |
| B. Anchor + portable | 0.5 | short | 8.3% [6.9%, 9.7%] | 5.9% [4.7%, 7.2%] |
| B. Anchor + portable | 0.5 | deep | 4.6% [3.8%, 5.4%] | 3.0% [2.3%, 3.6%] |
| B. Anchor + portable | 1.0 | short | 7.3% [6.1%, 8.6%] | 5.2% [4.2%, 6.4%] |
| B. Anchor + portable | 1.0 | deep | 7.4% [6.1%, 8.6%] | 4.9% [3.9%, 5.9%] |
| B. Anchor + portable | 2.0 | short | 6.0% [5.0%, 7.1%] | 4.3% [3.4%, 5.3%] |
| B. Anchor + portable | 2.0 | deep | 10.7% [9.0%, 12.5%] | 7.2% [5.8%, 8.6%] |
| C. Tracking + fallback | 0.5 | short | 8.0% [6.7%, 9.3%] | 5.9% [4.7%, 7.2%] |
| C. Tracking + fallback | 0.5 | deep | 5.5% [4.4%, 6.6%] | 2.9% [2.3%, 3.6%] |
| C. Tracking + fallback | 1.0 | short | 7.0% [5.8%, 8.2%] | 5.3% [4.2%, 6.4%] |
| C. Tracking + fallback | 1.0 | deep | 8.2% [6.7%, 9.8%] | 4.8% [3.7%, 5.8%] |
| C. Tracking + fallback | 2.0 | short | 5.8% [4.7%, 6.8%] | 4.4% [3.5%, 5.3%] |
| C. Tracking + fallback | 2.0 | deep | 11.2% [9.3%, 13.3%] | 7.1% [5.6%, 8.5%] |

Portable holdout, all eligible dropbacks.

| Season | Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | A. Realized | short | 2328 | 1804.0 | 6.089 | 68.3% | 29.9% | 0.0% | 0.0% | 1.8% | 52.3% |
| 2022 | A. Realized | deep | 2328 | 524.0 | 11.281 | 43.1% | 51.7% | 0.0% | 0.0% | 5.2% | 73.1% |
| 2022 | B. Anchor + portable | short | 2665 | 1969.4 | 5.598 | 58.2% | 27.3% | 7.5% | 5.1% | 1.9% | 49.4% |
| 2022 | B. Anchor + portable | deep | 2665 | 695.6 | 8.130 | 44.9% | 39.4% | 7.8% | 4.9% | 3.1% | 60.8% |
| 2022 | Portable only | short | 2665 | 1976.1 | 6.185 | 54.7% | 30.5% | 7.5% | 5.1% | 2.2% | 52.7% |
| 2022 | Portable only | deep | 2665 | 688.9 | 6.471 | 54.7% | 30.2% | 7.9% | 4.9% | 2.3% | 51.6% |
| 2023 | A. Realized | short | 2477 | 1906.0 | 6.007 | 67.9% | 30.7% | 0.0% | 0.0% | 1.4% | 51.4% |
| 2023 | A. Realized | deep | 2477 | 571.0 | 11.734 | 44.8% | 49.6% | 0.0% | 0.0% | 5.6% | 75.1% |
| 2023 | B. Anchor + portable | short | 2867 | 2085.9 | 5.374 | 57.1% | 27.9% | 7.5% | 6.0% | 1.4% | 49.4% |
| 2023 | B. Anchor + portable | deep | 2867 | 781.1 | 8.558 | 45.9% | 36.7% | 7.6% | 6.0% | 3.7% | 60.3% |
| 2023 | Portable only | short | 2867 | 2100.1 | 6.153 | 54.2% | 30.3% | 7.5% | 6.0% | 2.0% | 52.6% |
| 2023 | Portable only | deep | 2867 | 766.9 | 6.483 | 53.7% | 30.3% | 7.8% | 6.1% | 2.1% | 51.7% |
| 2024 | A. Realized | short | 2618 | 1986.0 | 6.144 | 69.5% | 29.0% | 0.0% | 0.0% | 1.6% | 50.1% |
| 2024 | A. Realized | deep | 2618 | 632.0 | 11.850 | 45.4% | 50.6% | 0.0% | 0.0% | 4.0% | 71.2% |
| 2024 | B. Anchor + portable | short | 3008 | 2113.8 | 5.542 | 59.2% | 26.2% | 7.5% | 5.6% | 1.5% | 47.4% |
| 2024 | B. Anchor + portable | deep | 3008 | 894.2 | 8.819 | 46.4% | 38.3% | 7.0% | 5.6% | 2.8% | 58.3% |
| 2024 | Portable only | short | 3008 | 2152.7 | 6.329 | 55.2% | 30.0% | 7.4% | 5.5% | 1.9% | 51.1% |
| 2024 | Portable only | deep | 3008 | 855.3 | 6.988 | 56.1% | 29.0% | 7.3% | 5.9% | 1.7% | 49.6% |
| 2025 | A. Realized | short | 2394 | 1807.0 | 6.088 | 68.2% | 30.1% | 0.0% | 0.0% | 1.7% | 50.5% |
| 2025 | A. Realized | deep | 2394 | 587.0 | 12.140 | 46.2% | 49.7% | 0.0% | 0.0% | 4.1% | 72.9% |
| 2025 | B. Anchor + portable | short | 2769 | 2016.8 | 5.447 | 57.1% | 27.8% | 8.2% | 5.4% | 1.5% | 48.3% |
| 2025 | B. Anchor + portable | deep | 2769 | 752.2 | 9.031 | 46.9% | 36.5% | 7.9% | 5.5% | 3.1% | 58.6% |
| 2025 | Portable only | short | 2769 | 2043.0 | 6.313 | 54.4% | 30.3% | 8.0% | 5.4% | 1.9% | 51.4% |
| 2025 | Portable only | deep | 2769 | 726.0 | 6.722 | 54.1% | 29.9% | 8.2% | 5.7% | 2.1% | 50.3% |

| Season | Definition | Call | Sack rate (95% CI) | Scramble rate (95% CI) |
| --- | --- | --- | --- | --- |
| 2022 | B. Anchor + portable | short | 7.5% [6.3%, 8.8%] | 5.1% [4.1%, 6.3%] |
| 2022 | B. Anchor + portable | deep | 7.8% [6.5%, 9.1%] | 4.9% [3.9%, 5.9%] |
| 2022 | Portable only | short | 7.5% [6.3%, 8.7%] | 5.1% [4.1%, 6.2%] |
| 2022 | Portable only | deep | 7.9% [6.6%, 9.1%] | 4.9% [3.9%, 6.0%] |
| 2023 | B. Anchor + portable | short | 7.5% [6.4%, 8.8%] | 6.0% [5.1%, 7.1%] |
| 2023 | B. Anchor + portable | deep | 7.6% [6.5%, 8.9%] | 6.0% [4.9%, 7.2%] |
| 2023 | Portable only | short | 7.5% [6.3%, 8.7%] | 6.0% [5.1%, 7.0%] |
| 2023 | Portable only | deep | 7.8% [6.6%, 9.0%] | 6.1% [5.0%, 7.2%] |
| 2024 | B. Anchor + portable | short | 7.5% [6.4%, 8.8%] | 5.6% [4.5%, 6.7%] |
| 2024 | B. Anchor + portable | deep | 7.0% [6.0%, 8.0%] | 5.6% [4.6%, 6.7%] |
| 2024 | Portable only | short | 7.4% [6.3%, 8.6%] | 5.5% [4.5%, 6.6%] |
| 2024 | Portable only | deep | 7.3% [6.3%, 8.4%] | 5.9% [4.9%, 6.9%] |
| 2025 | B. Anchor + portable | short | 8.2% [7.0%, 9.4%] | 5.4% [4.4%, 6.5%] |
| 2025 | B. Anchor + portable | deep | 7.9% [6.8%, 9.2%] | 5.5% [4.4%, 6.9%] |
| 2025 | Portable only | short | 8.0% [7.0%, 9.3%] | 5.4% [4.3%, 6.5%] |
| 2025 | Portable only | deep | 8.2% [7.0%, 9.5%] | 5.7% [4.7%, 6.9%] |

### code_1, 20 yards

BDB holdout predictions by observed outcome or raw FTN read code.

| Group | N | Anchors | Tracking used | Portable | C. Tracking + fallback | B. Anchor + portable |
| --- | --- | --- | --- | --- | --- | --- |
| sack | 180 | 0 | 160 | 15.5% | 17.8% | 15.5% |
| scramble | 126 | 0 | 0 | 14.4% | 14.4% | 14.4% |
| throw 1 | 1199 | 1199 | 1190 | 14.3% | 14.3% | 15.3% |
| throw 2 | 329 | 0 | 326 | 14.6% | 15.6% | 14.6% |
| throw CHK | 341 | 0 | 340 | 15.9% | 19.8% | 15.9% |
| throw DES | 16 | 16 | 11 | 10.8% | 13.5% | 6.2% |
| throw SD | 150 | 0 | 147 | 15.5% | 16.3% | 15.5% |
| throw blank | 24 | 0 | 24 | 15.6% | 12.6% | 15.6% |
| throwaway | 87 | 0 | 86 | 14.6% | 16.1% | 14.6% |

BDB holdout, all eligible dropbacks.

| Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 2146 | 1874.0 | 6.703 | 66.6% | 31.2% | 0.0% | 0.0% | 2.1% | 53.7% |
| A. Realized | deep | 2146 | 272.0 | 11.081 | 34.2% | 61.4% | 0.0% | 0.0% | 4.4% | 81.2% |
| B. Anchor + portable | short | 2452 | 2079.2 | 5.928 | 57.2% | 28.3% | 7.3% | 5.2% | 2.0% | 50.6% |
| B. Anchor + portable | deep | 2452 | 372.8 | 8.296 | 41.0% | 43.7% | 7.5% | 4.9% | 3.0% | 64.8% |
| C. Tracking + fallback | short | 2452 | 2068.0 | 6.238 | 55.3% | 30.3% | 7.2% | 5.2% | 2.0% | 52.5% |
| C. Tracking + fallback | deep | 2452 | 384.0 | 6.559 | 51.9% | 32.5% | 8.4% | 4.7% | 2.5% | 53.9% |
| D. Legacy #16 | short | 2263 | 1233.0 | 5.753 | 65.0% | 26.2% | 6.9% | 0.0% | 1.9% | 48.0% |
| D. Legacy #16 | deep | 2263 | 1030.0 | 7.079 | 52.2% | 36.8% | 8.3% | 0.0% | 2.7% | 57.7% |

| Definition | Call | <−10 | −10:−6 | −5:−2 | −1 | 0 | 1 | 2 | 3 | 4 | 5:6 | 7:9 | 10:14 | 15:19 | 20:29 | 30:39 | 40:59 | 60+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 0.0% | 0.1% | 0.5% | 0.3% | 34.2% | 1.7% | 2.5% | 2.8% | 4.4% | 10.8% | 14.2% | 14.4% | 8.3% | 4.6% | 0.6% | 0.5% | 0.1% |
| A. Realized | deep | 0.0% | 0.0% | 0.0% | 0.0% | 65.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 18.0% | 8.5% | 6.6% | 1.1% |
| B. Anchor + portable | short | 0.6% | 4.6% | 1.8% | 0.6% | 31.4% | 1.8% | 2.4% | 2.9% | 4.2% | 10.0% | 12.9% | 12.9% | 7.5% | 4.8% | 0.8% | 0.6% | 0.2% |
| B. Anchor + portable | deep | 0.7% | 4.7% | 1.6% | 0.4% | 47.6% | 0.9% | 1.4% | 1.6% | 1.8% | 3.8% | 5.6% | 5.4% | 3.1% | 11.4% | 5.1% | 4.1% | 0.7% |
| C. Tracking + fallback | short | 0.6% | 4.4% | 1.8% | 0.6% | 33.5% | 1.8% | 2.3% | 2.8% | 4.0% | 9.5% | 12.0% | 11.9% | 6.7% | 5.5% | 1.4% | 1.1% | 0.2% |
| C. Tracking + fallback | deep | 0.8% | 5.7% | 1.6% | 0.4% | 36.0% | 1.2% | 1.9% | 2.3% | 3.2% | 6.9% | 10.8% | 11.2% | 7.2% | 7.2% | 1.8% | 1.3% | 0.4% |
| D. Legacy #16 | short | 0.8% | 4.4% | 1.8% | 0.7% | 29.1% | 2.0% | 2.0% | 3.2% | 5.4% | 12.1% | 14.0% | 11.5% | 6.7% | 4.8% | 1.2% | 0.1% | 0.1% |
| D. Legacy #16 | deep | 0.6% | 5.4% | 1.8% | 0.4% | 40.4% | 0.7% | 2.0% | 1.3% | 1.6% | 5.1% | 9.0% | 12.4% | 7.0% | 7.4% | 1.9% | 2.5% | 0.4% |

BDB holdout, common support across all definitions. Nonthrows are absent here by construction.

| Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 2093 | 1839.0 | 6.818 | 67.8% | 30.0% | 0.0% | 0.0% | 2.2% | 52.9% |
| A. Realized | deep | 2093 | 254.0 | 11.866 | 36.6% | 59.1% | 0.0% | 0.0% | 4.3% | 79.9% |
| B. Anchor + portable | short | 2093 | 1781.4 | 6.975 | 66.6% | 31.1% | 0.0% | 0.0% | 2.3% | 53.8% |
| B. Anchor + portable | deep | 2093 | 311.6 | 10.038 | 49.1% | 47.7% | 0.0% | 0.0% | 3.2% | 69.7% |
| C. Tracking + fallback | short | 2093 | 1768.3 | 7.333 | 64.5% | 33.1% | 0.0% | 0.0% | 2.3% | 55.8% |
| C. Tracking + fallback | deep | 2093 | 324.7 | 7.967 | 61.3% | 35.8% | 0.0% | 0.0% | 2.9% | 58.1% |
| D. Legacy #16 | short | 2093 | 1148.0 | 6.693 | 69.9% | 28.1% | 0.0% | 0.0% | 2.0% | 51.2% |
| D. Legacy #16 | deep | 2093 | 945.0 | 8.328 | 56.9% | 40.1% | 0.0% | 0.0% | 3.0% | 62.2% |

Sack and scramble allocation sensitivity on the BDB holdout, with 95% game-bootstrap intervals.

| Definition | Odds multiplier on nonthrows | Call | Sack rate | Scramble rate |
| --- | --- | --- | --- | --- |
| B. Anchor + portable | 0.5 | short | 7.8% [6.6%, 9.2%] | 5.5% [4.4%, 6.7%] |
| B. Anchor + portable | 0.5 | deep | 4.4% [3.6%, 5.2%] | 2.8% [2.2%, 3.5%] |
| B. Anchor + portable | 1.0 | short | 7.3% [6.1%, 8.6%] | 5.2% [4.1%, 6.3%] |
| B. Anchor + portable | 1.0 | deep | 7.5% [6.2%, 8.9%] | 4.9% [3.8%, 6.0%] |
| B. Anchor + portable | 2.0 | short | 6.5% [5.4%, 7.6%] | 4.6% [3.7%, 5.6%] |
| B. Anchor + portable | 2.0 | deep | 11.8% [9.9%, 13.7%] | 7.7% [6.1%, 9.4%] |
| C. Tracking + fallback | 0.5 | short | 7.7% [6.5%, 9.0%] | 5.6% [4.4%, 6.7%] |
| C. Tracking + fallback | 0.5 | deep | 5.1% [4.0%, 6.3%] | 2.7% [2.1%, 3.4%] |
| C. Tracking + fallback | 1.0 | short | 7.2% [6.0%, 8.4%] | 5.2% [4.2%, 6.3%] |
| C. Tracking + fallback | 1.0 | deep | 8.4% [6.7%, 10.1%] | 4.7% [3.7%, 5.8%] |
| C. Tracking + fallback | 2.0 | short | 6.3% [5.2%, 7.4%] | 4.6% [3.7%, 5.7%] |
| C. Tracking + fallback | 2.0 | deep | 12.4% [10.0%, 14.7%] | 7.5% [5.9%, 9.1%] |

Portable holdout, all eligible dropbacks.

| Season | Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | A. Realized | short | 2328 | 2037.0 | 6.705 | 66.7% | 31.2% | 0.0% | 0.0% | 2.1% | 53.6% |
| 2022 | A. Realized | deep | 2328 | 291.0 | 11.127 | 34.4% | 60.1% | 0.0% | 0.0% | 5.5% | 80.8% |
| 2022 | B. Anchor + portable | short | 2665 | 2266.5 | 5.912 | 57.2% | 28.2% | 7.5% | 5.1% | 2.0% | 50.3% |
| 2022 | B. Anchor + portable | deep | 2665 | 398.5 | 8.232 | 40.8% | 43.0% | 7.9% | 4.9% | 3.4% | 64.3% |
| 2022 | Portable only | short | 2665 | 2271.6 | 6.224 | 54.7% | 30.5% | 7.5% | 5.1% | 2.2% | 52.6% |
| 2022 | Portable only | deep | 2665 | 393.4 | 6.462 | 54.6% | 30.2% | 8.0% | 4.9% | 2.3% | 51.4% |
| 2023 | A. Realized | short | 2477 | 2159.0 | 6.629 | 66.4% | 31.8% | 0.0% | 0.0% | 1.9% | 53.2% |
| 2023 | A. Realized | deep | 2477 | 318.0 | 12.069 | 36.8% | 57.2% | 0.0% | 0.0% | 6.0% | 82.1% |
| 2023 | B. Anchor + portable | short | 2867 | 2426.2 | 5.786 | 56.3% | 28.5% | 7.5% | 6.0% | 1.7% | 50.4% |
| 2023 | B. Anchor + portable | deep | 2867 | 440.8 | 8.743 | 41.9% | 40.0% | 7.8% | 6.1% | 4.2% | 62.9% |
| 2023 | Portable only | short | 2867 | 2426.1 | 6.197 | 54.1% | 30.3% | 7.5% | 6.0% | 2.1% | 52.5% |
| 2023 | Portable only | deep | 2867 | 440.9 | 6.483 | 53.6% | 30.4% | 7.8% | 6.1% | 2.1% | 51.6% |
| 2024 | A. Realized | short | 2618 | 2260.0 | 6.775 | 67.8% | 30.3% | 0.0% | 0.0% | 1.9% | 51.4% |
| 2024 | A. Realized | deep | 2618 | 358.0 | 12.232 | 37.4% | 58.7% | 0.0% | 0.0% | 3.9% | 78.8% |
| 2024 | B. Anchor + portable | short | 3008 | 2507.8 | 6.046 | 58.3% | 27.0% | 7.5% | 5.6% | 1.6% | 48.1% |
| 2024 | B. Anchor + portable | deep | 3008 | 500.2 | 8.876 | 40.9% | 43.5% | 7.0% | 5.6% | 3.0% | 63.5% |
| 2024 | Portable only | short | 3008 | 2534.2 | 6.424 | 55.3% | 29.9% | 7.4% | 5.5% | 1.9% | 50.9% |
| 2024 | Portable only | deep | 3008 | 473.8 | 7.009 | 55.9% | 29.1% | 7.4% | 5.9% | 1.7% | 49.3% |
| 2025 | A. Realized | short | 2394 | 2048.0 | 6.766 | 67.0% | 31.2% | 0.0% | 0.0% | 1.9% | 51.8% |
| 2025 | A. Realized | deep | 2394 | 346.0 | 12.341 | 38.2% | 57.2% | 0.0% | 0.0% | 4.6% | 80.9% |
| 2025 | B. Anchor + portable | short | 2769 | 2346.4 | 5.932 | 56.7% | 28.0% | 8.1% | 5.5% | 1.7% | 48.7% |
| 2025 | B. Anchor + portable | deep | 2769 | 422.6 | 9.133 | 41.2% | 42.2% | 8.0% | 5.4% | 3.2% | 64.6% |
| 2025 | Portable only | short | 2769 | 2361.7 | 6.364 | 54.4% | 30.3% | 8.1% | 5.4% | 1.9% | 51.3% |
| 2025 | Portable only | deep | 2769 | 407.3 | 6.746 | 54.1% | 29.8% | 8.3% | 5.7% | 2.2% | 49.9% |

| Season | Definition | Call | Sack rate (95% CI) | Scramble rate (95% CI) |
| --- | --- | --- | --- | --- |
| 2022 | B. Anchor + portable | short | 7.5% [6.3%, 8.8%] | 5.1% [4.1%, 6.2%] |
| 2022 | B. Anchor + portable | deep | 7.9% [6.6%, 9.3%] | 4.9% [3.8%, 6.0%] |
| 2022 | Portable only | short | 7.5% [6.3%, 8.7%] | 5.1% [4.1%, 6.2%] |
| 2022 | Portable only | deep | 8.0% [6.7%, 9.3%] | 4.9% [3.9%, 6.0%] |
| 2023 | B. Anchor + portable | short | 7.5% [6.4%, 8.8%] | 6.0% [5.1%, 7.1%] |
| 2023 | B. Anchor + portable | deep | 7.8% [6.7%, 9.1%] | 6.1% [5.0%, 7.3%] |
| 2023 | Portable only | short | 7.5% [6.4%, 8.8%] | 6.0% [5.1%, 7.0%] |
| 2023 | Portable only | deep | 7.8% [6.6%, 9.0%] | 6.1% [5.0%, 7.2%] |
| 2024 | B. Anchor + portable | short | 7.5% [6.3%, 8.7%] | 5.6% [4.6%, 6.7%] |
| 2024 | B. Anchor + portable | deep | 7.0% [6.0%, 8.1%] | 5.6% [4.6%, 6.6%] |
| 2024 | Portable only | short | 7.4% [6.3%, 8.6%] | 5.5% [4.5%, 6.6%] |
| 2024 | Portable only | deep | 7.4% [6.3%, 8.5%] | 5.9% [4.9%, 6.9%] |
| 2025 | B. Anchor + portable | short | 8.1% [7.0%, 9.3%] | 5.5% [4.4%, 6.6%] |
| 2025 | B. Anchor + portable | deep | 8.0% [6.7%, 9.6%] | 5.4% [4.4%, 6.8%] |
| 2025 | Portable only | short | 8.1% [7.0%, 9.3%] | 5.4% [4.4%, 6.5%] |
| 2025 | Portable only | deep | 8.3% [7.1%, 9.6%] | 5.7% [4.6%, 6.8%] |

### dictionary, 15 yards

BDB holdout predictions by observed outcome or raw FTN read code.

| Group | N | Anchors | Tracking used | Portable | C. Tracking + fallback | B. Anchor + portable |
| --- | --- | --- | --- | --- | --- | --- |
| sack | 180 | 0 | 160 | 7.6% | 11.2% | 7.6% |
| scramble | 126 | 0 | 0 | 9.1% | 9.1% | 9.1% |
| throw 1 | 1199 | 0 | 1190 | 6.9% | 9.4% | 6.9% |
| throw 2 | 329 | 0 | 326 | 7.2% | 9.1% | 7.2% |
| throw CHK | 341 | 0 | 340 | 6.5% | 8.2% | 6.5% |
| throw DES | 16 | 16 | 11 | 5.0% | 15.4% | 12.5% |
| throw SD | 150 | 0 | 147 | 7.2% | 9.3% | 7.2% |
| throw blank | 24 | 24 | 24 | 6.1% | 8.3% | 4.2% |
| throwaway | 87 | 0 | 86 | 5.6% | 6.1% | 5.6% |

BDB holdout, all eligible dropbacks.

| Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 2146 | 1655.0 | 6.060 | 68.2% | 30.0% | 0.0% | 0.0% | 1.8% | 52.4% |
| A. Realized | deep | 2146 | 491.0 | 11.297 | 43.4% | 52.1% | 0.0% | 0.0% | 4.5% | 73.1% |
| B. Anchor + portable | short | 2452 | 2279.5 | 6.268 | 54.8% | 30.7% | 7.3% | 5.0% | 2.1% | 52.9% |
| B. Anchor + portable | deep | 2452 | 172.5 | 6.555 | 53.5% | 29.9% | 7.9% | 6.6% | 2.0% | 50.3% |
| C. Tracking + fallback | short | 2452 | 2226.4 | 6.256 | 55.0% | 30.5% | 7.2% | 5.1% | 2.2% | 52.9% |
| C. Tracking + fallback | deep | 2452 | 225.6 | 6.605 | 51.9% | 32.5% | 9.0% | 5.1% | 1.6% | 50.6% |
| D. Legacy #16 | short | 2263 | 1233.0 | 5.753 | 65.0% | 26.2% | 6.9% | 0.0% | 1.9% | 48.0% |
| D. Legacy #16 | deep | 2263 | 1030.0 | 7.079 | 52.2% | 36.8% | 8.3% | 0.0% | 2.7% | 57.7% |

| Definition | Call | <−10 | −10:−6 | −5:−2 | −1 | 0 | 1 | 2 | 3 | 4 | 5:6 | 7:9 | 10:14 | 15:19 | 20:29 | 30:39 | 40:59 | 60+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 0.0% | 0.1% | 0.5% | 0.4% | 32.7% | 1.9% | 2.8% | 3.2% | 5.0% | 12.3% | 16.1% | 16.3% | 5.3% | 2.6% | 0.6% | 0.2% | 0.1% |
| A. Realized | deep | 0.0% | 0.0% | 0.0% | 0.0% | 56.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 14.1% | 18.7% | 5.1% | 4.7% | 0.8% |
| B. Anchor + portable | short | 0.6% | 4.6% | 1.8% | 0.5% | 34.0% | 1.7% | 2.2% | 2.8% | 3.9% | 9.1% | 11.8% | 11.8% | 6.7% | 5.8% | 1.4% | 1.1% | 0.2% |
| B. Anchor + portable | deep | 0.8% | 4.9% | 1.7% | 0.5% | 33.0% | 1.9% | 1.7% | 2.3% | 3.9% | 8.6% | 11.6% | 11.9% | 8.5% | 5.7% | 1.7% | 1.0% | 0.3% |
| C. Tracking + fallback | short | 0.6% | 4.5% | 1.8% | 0.5% | 33.7% | 1.7% | 2.3% | 2.7% | 3.9% | 9.3% | 12.1% | 11.9% | 6.5% | 5.8% | 1.4% | 1.0% | 0.2% |
| C. Tracking + fallback | deep | 1.1% | 5.7% | 1.6% | 1.1% | 35.5% | 1.2% | 1.5% | 2.8% | 3.2% | 7.2% | 9.4% | 10.4% | 9.5% | 6.0% | 1.8% | 1.7% | 0.3% |
| D. Legacy #16 | short | 0.8% | 4.4% | 1.8% | 0.7% | 29.1% | 2.0% | 2.0% | 3.2% | 5.4% | 12.1% | 14.0% | 11.5% | 6.7% | 4.8% | 1.2% | 0.1% | 0.1% |
| D. Legacy #16 | deep | 0.6% | 5.4% | 1.8% | 0.4% | 40.4% | 0.7% | 2.0% | 1.3% | 1.6% | 5.1% | 9.0% | 12.4% | 7.0% | 7.4% | 1.9% | 2.5% | 0.4% |

BDB holdout, common support across all definitions. Nonthrows are absent here by construction.

| Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 2093 | 1627.0 | 6.150 | 69.3% | 28.9% | 0.0% | 0.0% | 1.8% | 51.8% |
| A. Realized | deep | 2093 | 466.0 | 11.903 | 45.7% | 49.8% | 0.0% | 0.0% | 4.5% | 71.7% |
| B. Anchor + portable | short | 2093 | 1949.2 | 7.403 | 64.0% | 33.5% | 0.0% | 0.0% | 2.4% | 56.3% |
| B. Anchor + portable | deep | 2093 | 143.8 | 7.810 | 64.1% | 33.5% | 0.0% | 0.0% | 2.4% | 54.6% |
| C. Tracking + fallback | short | 2093 | 1904.1 | 7.364 | 64.2% | 33.3% | 0.0% | 0.0% | 2.5% | 56.3% |
| C. Tracking + fallback | deep | 2093 | 188.9 | 8.109 | 61.9% | 36.3% | 0.0% | 0.0% | 1.8% | 54.9% |
| D. Legacy #16 | short | 2093 | 1148.0 | 6.693 | 69.9% | 28.1% | 0.0% | 0.0% | 2.0% | 51.2% |
| D. Legacy #16 | deep | 2093 | 945.0 | 8.328 | 56.9% | 40.1% | 0.0% | 0.0% | 3.0% | 62.2% |

Sack and scramble allocation sensitivity on the BDB holdout, with 95% game-bootstrap intervals.

| Definition | Odds multiplier on nonthrows | Call | Sack rate | Scramble rate |
| --- | --- | --- | --- | --- |
| B. Anchor + portable | 0.5 | short | 7.5% [6.3%, 8.8%] | 5.2% [4.2%, 6.3%] |
| B. Anchor + portable | 0.5 | deep | 4.5% [3.6%, 5.3%] | 3.9% [2.9%, 4.9%] |
| B. Anchor + portable | 1.0 | short | 7.3% [6.1%, 8.5%] | 5.0% [4.0%, 6.1%] |
| B. Anchor + portable | 1.0 | deep | 7.9% [6.5%, 9.4%] | 6.6% [5.0%, 8.3%] |
| B. Anchor + portable | 2.0 | short | 6.9% [5.8%, 8.0%] | 4.7% [3.7%, 5.7%] |
| B. Anchor + portable | 2.0 | deep | 12.9% [10.7%, 15.1%] | 10.4% [8.0%, 12.8%] |
| C. Tracking + fallback | 0.5 | short | 7.4% [6.3%, 8.6%] | 5.4% [4.3%, 6.5%] |
| C. Tracking + fallback | 0.5 | deep | 6.3% [3.9%, 9.1%] | 2.9% [2.2%, 3.8%] |
| C. Tracking + fallback | 1.0 | short | 7.2% [6.0%, 8.3%] | 5.1% [4.1%, 6.3%] |
| C. Tracking + fallback | 1.0 | deep | 9.0% [6.0%, 12.2%] | 5.1% [3.8%, 6.4%] |
| C. Tracking + fallback | 2.0 | short | 6.8% [5.7%, 7.9%] | 4.8% [3.8%, 5.8%] |
| C. Tracking + fallback | 2.0 | deep | 12.1% [8.6%, 15.6%] | 8.2% [6.3%, 10.2%] |

Portable holdout, all eligible dropbacks.

| Season | Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | A. Realized | short | 2328 | 1804.0 | 6.089 | 68.3% | 29.9% | 0.0% | 0.0% | 1.8% | 52.3% |
| 2022 | A. Realized | deep | 2328 | 524.0 | 11.281 | 43.1% | 51.7% | 0.0% | 0.0% | 5.2% | 73.1% |
| 2022 | B. Anchor + portable | short | 2665 | 2479.3 | 6.238 | 54.8% | 30.5% | 7.5% | 4.9% | 2.2% | 52.6% |
| 2022 | B. Anchor + portable | deep | 2665 | 185.7 | 6.532 | 53.4% | 29.6% | 8.2% | 6.6% | 2.1% | 49.8% |
| 2022 | Portable only | short | 2665 | 2479.7 | 6.256 | 54.8% | 30.5% | 7.5% | 4.9% | 2.2% | 52.6% |
| 2022 | Portable only | deep | 2665 | 185.3 | 6.300 | 53.2% | 29.8% | 8.2% | 6.7% | 2.2% | 49.6% |
| 2023 | A. Realized | short | 2477 | 1906.0 | 6.007 | 67.9% | 30.7% | 0.0% | 0.0% | 1.4% | 51.4% |
| 2023 | A. Realized | deep | 2477 | 571.0 | 11.734 | 44.8% | 49.6% | 0.0% | 0.0% | 5.6% | 75.1% |
| 2023 | B. Anchor + portable | short | 2867 | 2676.0 | 6.250 | 54.2% | 30.2% | 7.6% | 6.0% | 2.0% | 52.4% |
| 2023 | B. Anchor + portable | deep | 2867 | 191.0 | 6.108 | 52.4% | 30.8% | 7.7% | 6.7% | 2.3% | 52.0% |
| 2023 | Portable only | short | 2867 | 2676.6 | 6.244 | 54.1% | 30.3% | 7.6% | 6.0% | 2.1% | 52.4% |
| 2023 | Portable only | deep | 2867 | 190.4 | 6.196 | 53.6% | 30.1% | 7.7% | 6.8% | 1.8% | 51.0% |
| 2024 | A. Realized | short | 2618 | 1986.0 | 6.144 | 69.5% | 29.0% | 0.0% | 0.0% | 1.6% | 50.1% |
| 2024 | A. Realized | deep | 2618 | 632.0 | 11.850 | 45.4% | 50.6% | 0.0% | 0.0% | 4.0% | 71.2% |
| 2024 | B. Anchor + portable | short | 3008 | 2800.7 | 6.467 | 55.5% | 29.7% | 7.4% | 5.6% | 1.8% | 50.7% |
| 2024 | B. Anchor + portable | deep | 3008 | 207.3 | 7.181 | 53.7% | 30.7% | 7.4% | 6.0% | 2.2% | 50.5% |
| 2024 | Portable only | short | 3008 | 2807.0 | 6.509 | 55.5% | 29.8% | 7.4% | 5.5% | 1.9% | 50.7% |
| 2024 | Portable only | deep | 3008 | 201.0 | 6.622 | 54.5% | 29.7% | 7.7% | 6.2% | 1.9% | 49.5% |
| 2025 | A. Realized | short | 2394 | 1807.0 | 6.088 | 68.2% | 30.1% | 0.0% | 0.0% | 1.7% | 50.5% |
| 2025 | A. Realized | deep | 2394 | 587.0 | 12.140 | 46.2% | 49.7% | 0.0% | 0.0% | 4.1% | 72.9% |
| 2025 | B. Anchor + portable | short | 2769 | 2596.1 | 6.413 | 54.3% | 30.2% | 8.1% | 5.5% | 1.9% | 51.1% |
| 2025 | B. Anchor + portable | deep | 2769 | 172.9 | 6.528 | 54.0% | 30.0% | 8.3% | 5.5% | 2.2% | 50.4% |
| 2025 | Portable only | short | 2769 | 2595.6 | 6.421 | 54.3% | 30.2% | 8.1% | 5.5% | 1.9% | 51.2% |
| 2025 | Portable only | deep | 2769 | 173.4 | 6.410 | 54.4% | 29.7% | 8.3% | 5.4% | 2.2% | 49.8% |

| Season | Definition | Call | Sack rate (95% CI) | Scramble rate (95% CI) |
| --- | --- | --- | --- | --- |
| 2022 | B. Anchor + portable | short | 7.5% [6.4%, 8.8%] | 4.9% [4.0%, 6.0%] |
| 2022 | B. Anchor + portable | deep | 8.2% [6.8%, 9.7%] | 6.6% [5.1%, 8.3%] |
| 2022 | Portable only | short | 7.5% [6.4%, 8.8%] | 4.9% [4.0%, 6.0%] |
| 2022 | Portable only | deep | 8.2% [6.8%, 9.8%] | 6.7% [5.1%, 8.3%] |
| 2023 | B. Anchor + portable | short | 7.6% [6.4%, 8.8%] | 6.0% [5.1%, 7.0%] |
| 2023 | B. Anchor + portable | deep | 7.7% [6.3%, 9.2%] | 6.7% [5.3%, 8.3%] |
| 2023 | Portable only | short | 7.6% [6.4%, 8.8%] | 6.0% [5.1%, 7.0%] |
| 2023 | Portable only | deep | 7.7% [6.4%, 9.2%] | 6.8% [5.3%, 8.3%] |
| 2024 | B. Anchor + portable | short | 7.4% [6.3%, 8.5%] | 5.6% [4.6%, 6.6%] |
| 2024 | B. Anchor + portable | deep | 7.4% [6.1%, 9.0%] | 6.0% [4.7%, 7.5%] |
| 2024 | Portable only | short | 7.4% [6.3%, 8.5%] | 5.5% [4.6%, 6.6%] |
| 2024 | Portable only | deep | 7.7% [6.3%, 9.2%] | 6.2% [4.9%, 7.6%] |
| 2025 | B. Anchor + portable | short | 8.1% [7.0%, 9.3%] | 5.5% [4.5%, 6.6%] |
| 2025 | B. Anchor + portable | deep | 8.3% [7.2%, 9.7%] | 5.5% [4.2%, 7.2%] |
| 2025 | Portable only | short | 8.1% [7.0%, 9.3%] | 5.5% [4.4%, 6.6%] |
| 2025 | Portable only | deep | 8.3% [7.1%, 9.6%] | 5.4% [4.2%, 7.1%] |

### dictionary, 20 yards

BDB holdout predictions by observed outcome or raw FTN read code.

| Group | N | Anchors | Tracking used | Portable | C. Tracking + fallback | B. Anchor + portable |
| --- | --- | --- | --- | --- | --- | --- |
| sack | 180 | 0 | 160 | 3.9% | 6.8% | 3.9% |
| scramble | 126 | 0 | 0 | 4.7% | 4.7% | 4.7% |
| throw 1 | 1199 | 0 | 1190 | 3.1% | 5.7% | 3.1% |
| throw 2 | 329 | 0 | 326 | 3.4% | 6.2% | 3.4% |
| throw CHK | 341 | 0 | 340 | 3.1% | 5.4% | 3.1% |
| throw DES | 16 | 16 | 11 | 3.4% | 5.4% | 6.2% |
| throw SD | 150 | 0 | 147 | 3.9% | 5.5% | 3.9% |
| throw blank | 24 | 24 | 24 | 3.2% | 7.4% | 0.0% |
| throwaway | 87 | 0 | 86 | 2.6% | 2.9% | 2.6% |

BDB holdout, all eligible dropbacks.

| Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 2146 | 1874.0 | 6.703 | 66.6% | 31.2% | 0.0% | 0.0% | 2.1% | 53.7% |
| A. Realized | deep | 2146 | 272.0 | 11.081 | 34.2% | 61.4% | 0.0% | 0.0% | 4.4% | 81.2% |
| B. Anchor + portable | short | 2452 | 2370.4 | 6.276 | 54.8% | 30.7% | 7.3% | 5.1% | 2.1% | 52.8% |
| B. Anchor + portable | deep | 2452 | 81.6 | 6.642 | 53.1% | 29.1% | 8.7% | 7.2% | 1.9% | 50.9% |
| C. Tracking + fallback | short | 2452 | 2312.8 | 6.248 | 54.8% | 30.6% | 7.3% | 5.2% | 2.2% | 53.1% |
| C. Tracking + fallback | deep | 2452 | 139.2 | 6.945 | 54.1% | 31.5% | 8.7% | 4.2% | 1.4% | 46.8% |
| D. Legacy #16 | short | 2263 | 1233.0 | 5.753 | 65.0% | 26.2% | 6.9% | 0.0% | 1.9% | 48.0% |
| D. Legacy #16 | deep | 2263 | 1030.0 | 7.079 | 52.2% | 36.8% | 8.3% | 0.0% | 2.7% | 57.7% |

| Definition | Call | <−10 | −10:−6 | −5:−2 | −1 | 0 | 1 | 2 | 3 | 4 | 5:6 | 7:9 | 10:14 | 15:19 | 20:29 | 30:39 | 40:59 | 60+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 0.0% | 0.1% | 0.5% | 0.3% | 34.2% | 1.7% | 2.5% | 2.8% | 4.4% | 10.8% | 14.2% | 14.4% | 8.3% | 4.6% | 0.6% | 0.5% | 0.1% |
| A. Realized | deep | 0.0% | 0.0% | 0.0% | 0.0% | 65.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 18.0% | 8.5% | 6.6% | 1.1% |
| B. Anchor + portable | short | 0.6% | 4.6% | 1.7% | 0.5% | 34.0% | 1.7% | 2.2% | 2.7% | 3.9% | 9.1% | 11.8% | 11.8% | 6.8% | 5.8% | 1.4% | 1.1% | 0.2% |
| B. Anchor + portable | deep | 0.7% | 5.6% | 1.9% | 0.5% | 32.0% | 1.9% | 1.7% | 2.6% | 3.8% | 8.6% | 11.8% | 12.0% | 7.1% | 6.1% | 2.3% | 1.2% | 0.2% |
| C. Tracking + fallback | short | 0.6% | 4.5% | 1.7% | 0.5% | 33.9% | 1.7% | 2.3% | 2.8% | 3.9% | 9.1% | 11.9% | 11.8% | 6.8% | 5.7% | 1.4% | 1.0% | 0.3% |
| C. Tracking + fallback | deep | 0.7% | 5.8% | 2.4% | 0.7% | 33.6% | 1.0% | 1.3% | 2.3% | 2.8% | 9.4% | 10.5% | 11.2% | 6.9% | 6.9% | 1.8% | 2.6% | 0.1% |
| D. Legacy #16 | short | 0.8% | 4.4% | 1.8% | 0.7% | 29.1% | 2.0% | 2.0% | 3.2% | 5.4% | 12.1% | 14.0% | 11.5% | 6.7% | 4.8% | 1.2% | 0.1% | 0.1% |
| D. Legacy #16 | deep | 0.6% | 5.4% | 1.8% | 0.4% | 40.4% | 0.7% | 2.0% | 1.3% | 1.6% | 5.1% | 9.0% | 12.4% | 7.0% | 7.4% | 1.9% | 2.5% | 0.4% |

BDB holdout, common support across all definitions. Nonthrows are absent here by construction.

| Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Realized | short | 2093 | 1839.0 | 6.818 | 67.8% | 30.0% | 0.0% | 0.0% | 2.2% | 52.9% |
| A. Realized | deep | 2093 | 254.0 | 11.866 | 36.6% | 59.1% | 0.0% | 0.0% | 4.3% | 79.9% |
| B. Anchor + portable | short | 2093 | 2026.1 | 7.410 | 64.0% | 33.6% | 0.0% | 0.0% | 2.4% | 56.2% |
| B. Anchor + portable | deep | 2093 | 66.9 | 8.074 | 64.6% | 33.2% | 0.0% | 0.0% | 2.2% | 55.9% |
| C. Tracking + fallback | short | 2093 | 1975.2 | 7.367 | 64.0% | 33.5% | 0.0% | 0.0% | 2.5% | 56.6% |
| C. Tracking + fallback | deep | 2093 | 117.8 | 8.499 | 63.8% | 34.5% | 0.0% | 0.0% | 1.6% | 50.0% |
| D. Legacy #16 | short | 2093 | 1148.0 | 6.693 | 69.9% | 28.1% | 0.0% | 0.0% | 2.0% | 51.2% |
| D. Legacy #16 | deep | 2093 | 945.0 | 8.328 | 56.9% | 40.1% | 0.0% | 0.0% | 3.0% | 62.2% |

Sack and scramble allocation sensitivity on the BDB holdout, with 95% game-bootstrap intervals.

| Definition | Odds multiplier on nonthrows | Call | Sack rate | Scramble rate |
| --- | --- | --- | --- | --- |
| B. Anchor + portable | 0.5 | short | 7.4% [6.2%, 8.6%] | 5.2% [4.1%, 6.3%] |
| B. Anchor + portable | 0.5 | deep | 4.8% [3.9%, 5.8%] | 4.1% [3.1%, 5.1%] |
| B. Anchor + portable | 1.0 | short | 7.3% [6.1%, 8.5%] | 5.1% [4.0%, 6.2%] |
| B. Anchor + portable | 1.0 | deep | 8.7% [7.1%, 10.3%] | 7.2% [5.6%, 8.9%] |
| B. Anchor + portable | 2.0 | short | 7.1% [5.9%, 8.2%] | 4.9% [3.9%, 5.9%] |
| B. Anchor + portable | 2.0 | deep | 14.3% [12.0%, 16.7%] | 11.9% [9.4%, 14.3%] |
| C. Tracking + fallback | 0.5 | short | 7.4% [6.3%, 8.6%] | 5.3% [4.2%, 6.4%] |
| C. Tracking + fallback | 0.5 | deep | 5.9% [3.6%, 8.3%] | 2.3% [1.7%, 3.0%] |
| C. Tracking + fallback | 1.0 | short | 7.3% [6.1%, 8.4%] | 5.2% [4.1%, 6.3%] |
| C. Tracking + fallback | 1.0 | deep | 8.7% [5.8%, 11.8%] | 4.2% [3.2%, 5.5%] |
| C. Tracking + fallback | 2.0 | short | 7.0% [5.9%, 8.2%] | 5.0% [4.0%, 6.1%] |
| C. Tracking + fallback | 2.0 | deep | 12.2% [8.6%, 15.8%] | 7.3% [5.6%, 9.3%] |

Portable holdout, all eligible dropbacks.

| Season | Definition | Call | Assigned | Mass | Mean yards | complete | incomplete | sack | scramble | INT | clock stop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | A. Realized | short | 2328 | 2037.0 | 6.705 | 66.7% | 31.2% | 0.0% | 0.0% | 2.1% | 53.6% |
| 2022 | A. Realized | deep | 2328 | 291.0 | 11.127 | 34.4% | 60.1% | 0.0% | 0.0% | 5.5% | 80.8% |
| 2022 | B. Anchor + portable | short | 2665 | 2577.6 | 6.248 | 54.8% | 30.5% | 7.5% | 5.0% | 2.2% | 52.5% |
| 2022 | B. Anchor + portable | deep | 2665 | 87.4 | 6.584 | 52.8% | 29.0% | 9.0% | 7.2% | 2.0% | 50.4% |
| 2022 | Portable only | short | 2665 | 2577.0 | 6.260 | 54.8% | 30.5% | 7.5% | 5.0% | 2.2% | 52.5% |
| 2022 | Portable only | deep | 2665 | 88.0 | 6.223 | 52.2% | 29.6% | 8.9% | 7.2% | 2.1% | 49.9% |
| 2023 | A. Realized | short | 2477 | 2159.0 | 6.629 | 66.4% | 31.8% | 0.0% | 0.0% | 1.9% | 53.2% |
| 2023 | A. Realized | deep | 2477 | 318.0 | 12.069 | 36.8% | 57.2% | 0.0% | 0.0% | 6.0% | 82.1% |
| 2023 | B. Anchor + portable | short | 2867 | 2769.8 | 6.250 | 54.2% | 30.2% | 7.6% | 6.0% | 2.1% | 52.3% |
| 2023 | B. Anchor + portable | deep | 2867 | 97.2 | 5.985 | 51.2% | 31.7% | 7.7% | 7.2% | 2.2% | 52.5% |
| 2023 | Portable only | short | 2867 | 2769.6 | 6.247 | 54.1% | 30.3% | 7.6% | 6.0% | 2.1% | 52.4% |
| 2023 | Portable only | deep | 2867 | 97.4 | 6.068 | 52.5% | 30.4% | 7.6% | 7.2% | 2.3% | 51.5% |
| 2024 | A. Realized | short | 2618 | 2260.0 | 6.775 | 67.8% | 30.3% | 0.0% | 0.0% | 1.9% | 51.4% |
| 2024 | A. Realized | deep | 2618 | 358.0 | 12.232 | 37.4% | 58.7% | 0.0% | 0.0% | 3.9% | 78.8% |
| 2024 | B. Anchor + portable | short | 3008 | 2904.1 | 6.482 | 55.5% | 29.6% | 7.4% | 5.6% | 1.9% | 50.6% |
| 2024 | B. Anchor + portable | deep | 3008 | 103.9 | 7.488 | 53.0% | 33.5% | 7.1% | 4.9% | 1.6% | 52.4% |
| 2024 | Portable only | short | 3008 | 2912.8 | 6.517 | 55.4% | 29.7% | 7.4% | 5.6% | 1.9% | 50.7% |
| 2024 | Portable only | deep | 3008 | 95.2 | 6.485 | 54.5% | 30.6% | 7.7% | 5.3% | 1.8% | 50.1% |
| 2025 | A. Realized | short | 2394 | 2048.0 | 6.766 | 67.0% | 31.2% | 0.0% | 0.0% | 1.9% | 51.8% |
| 2025 | A. Realized | deep | 2394 | 346.0 | 12.341 | 38.2% | 57.2% | 0.0% | 0.0% | 4.6% | 80.9% |
| 2025 | B. Anchor + portable | short | 2769 | 2673.8 | 6.415 | 54.3% | 30.2% | 8.1% | 5.5% | 1.9% | 51.1% |
| 2025 | B. Anchor + portable | deep | 2769 | 95.2 | 6.566 | 53.8% | 30.7% | 8.1% | 4.8% | 2.5% | 51.5% |
| 2025 | Portable only | short | 2769 | 2674.1 | 6.423 | 54.3% | 30.2% | 8.1% | 5.5% | 1.9% | 51.1% |
| 2025 | Portable only | deep | 2769 | 94.9 | 6.340 | 54.4% | 30.1% | 8.1% | 4.8% | 2.5% | 50.5% |

| Season | Definition | Call | Sack rate (95% CI) | Scramble rate (95% CI) |
| --- | --- | --- | --- | --- |
| 2022 | B. Anchor + portable | short | 7.5% [6.4%, 8.8%] | 5.0% [4.0%, 6.1%] |
| 2022 | B. Anchor + portable | deep | 9.0% [7.4%, 10.7%] | 7.2% [5.6%, 8.9%] |
| 2022 | Portable only | short | 7.5% [6.4%, 8.8%] | 5.0% [4.0%, 6.1%] |
| 2022 | Portable only | deep | 8.9% [7.4%, 10.6%] | 7.2% [5.6%, 8.8%] |
| 2023 | B. Anchor + portable | short | 7.6% [6.4%, 8.8%] | 6.0% [5.1%, 7.0%] |
| 2023 | B. Anchor + portable | deep | 7.7% [6.4%, 9.1%] | 7.2% [5.7%, 8.8%] |
| 2023 | Portable only | short | 7.6% [6.4%, 8.8%] | 6.0% [5.1%, 7.0%] |
| 2023 | Portable only | deep | 7.6% [6.4%, 9.0%] | 7.2% [5.7%, 8.8%] |
| 2024 | B. Anchor + portable | short | 7.4% [6.3%, 8.6%] | 5.6% [4.6%, 6.7%] |
| 2024 | B. Anchor + portable | deep | 7.1% [5.6%, 8.8%] | 4.9% [3.6%, 6.3%] |
| 2024 | Portable only | short | 7.4% [6.3%, 8.5%] | 5.6% [4.6%, 6.6%] |
| 2024 | Portable only | deep | 7.7% [6.4%, 9.1%] | 5.3% [4.2%, 6.5%] |
| 2025 | B. Anchor + portable | short | 8.1% [7.0%, 9.3%] | 5.5% [4.5%, 6.6%] |
| 2025 | B. Anchor + portable | deep | 8.1% [6.8%, 9.6%] | 4.8% [3.9%, 5.8%] |
| 2025 | Portable only | short | 8.1% [7.0%, 9.3%] | 5.5% [4.5%, 6.6%] |
| 2025 | Portable only | deep | 8.1% [6.9%, 9.6%] | 4.8% [3.9%, 5.9%] |

## Input hashes

BDB source files are verified against [the #16 manifest](../offensive-actions/inputs.json). The portable inputs used for this run are listed below.

| File | SHA-256 |
| --- | --- |
| play_by_play_2022.parquet | 4c5cb1a1659ee858fcef2fbe33f5cbf5de6c9a3e4d2cd9ed89209092ff0b4d63 |
| pbp_participation_2022.parquet | 5f8d349316bf68de487ee0eb926706e65f5a8e37078c1faa37cb07cda2bf9e5e |
| ftn_charting_2022.parquet | 2846ef9bcc5f7298a5c783fb9a5edc85b3820c0b4943bf60a1217398e412985b |
| play_by_play_2023.parquet | 110cff7521eb00d6c93b9b9fce34676687158b069e917b93943518fd8b0db053 |
| pbp_participation_2023.parquet | b157736972248e6f71e0c5ad6c1010b71375a500a63944dc4956c65de263e5a6 |
| ftn_charting_2023.parquet | 162f0f48a8fca23f86a334c78e27f8daa7443e6b383beada0416b65c593b2c0e |
| play_by_play_2024.parquet | 01c6467c21672ef192dcd1cff42604be378dcda4fa7476f3d0f7c0e509775a3f |
| pbp_participation_2024.parquet | 5e8cf1f6a11bb2be573c3db1533c28a5658907302d1ad45ca769a4ca35890d7c |
| ftn_charting_2024.parquet | 9396c95effac1a81cc30efcf9c4c87ab89855548ae605404318ae949d4356119 |
| play_by_play_2025.parquet | 4137176d4fd558c95a9d857509452ac22c1b3d043a963471aff5fb66c666c7ce |
| pbp_participation_2025.parquet | 3b26b9487267f011fdbafbce133800ce964c963fdb8b27725abf65663cc46e0f |
| ftn_charting_2025.parquet | 2ee4b11962f4c91d426e0edeca5bbded078616ce0efab0710aa2b40b4cfad898 |

## Recommendation

Keep **short pass** and **deep pass** as distinct strategic actions and
mark historical intended depth **unknown** wherever independent call
evidence is absent. Use 15+ air yards as a **realized throw-depth**
category, with 20+ as a sensitivity cut, when describing observed
throws. That label can describe the ball's destination, including a
checkdown, and is unsuitable as a training label for the chosen action.

For retrospective sensitivity analysis only, use the 1.0 s
tracking probability on 2022 BDB weeks 1–9 and the portable
probability for missing tracking and eligible 2022–2025 dropbacks
outside BDB. Report which read mapping generated each probability.
Use tracking on sacks and throwaways where the landmark and route
evidence are complete. Use portable fallback for remaining sacks,
scrambles without charted runners, and throwaways without complete
tracking. In the production transition data, leave all those plays'
intended depth unknown. Outside 2022–2025 the portable proxy has no
tested coverage, so retain unknown depth there as well.
