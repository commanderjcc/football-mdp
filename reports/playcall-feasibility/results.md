# Reduced playcall feasibility audit

Fixed rules; retrospective 2021-2024 feasibility. One shallow prevent-label diagnostic trained on 2021, checked on 2022. No 2025, transition-model fitting, or causal validation.

## Verdict

**Partial feasibility, not a validated 5×5 action kernel.** Box commitment, charted pressure, and pass coverage are usable measured attributes. Full defensive packages on runs, intended short/long calls on sacks/scrambles, and comparable prevent identification across providers remain unresolved.

Audited 139,233 eligible snaps; retained 2,695 interception/lost-fumble records. Both candidate actions are populated on 74,777 (53.7%). This is not evidence that those labels are accurate intended calls.

These counts measure candidate label availability, not label accuracy or causal action effects.

| Season | Eligible snaps | Offense labeled | Defense labeled | Both labeled | Explicit prevent |
|---|---:|---:|---:|---:|---:|
| 2021 | 35,074 | 32,758 | 20,019 | 19,204 | 80 |
| 2022 | 34,823 | 32,449 | 19,477 | 18,634 | 84 |
| 2023 | 34,969 | 32,375 | 21,151 | 18,711 | 0 |
| 2024 | 34,367 | 31,784 | 20,668 | 18,228 | 0 |

## Matchup counts (all four seasons)

Unknown labels are retained; not reassigned.

| Offense | prevent | pressure | run_focused | balanced_man | balanced_zone | unknown |
|---|---:|---:|---:|---:|---:|---:|
| interior_run | 0 | 2 | 0 | 0 | 0 | 28317 |
| outside_run | 0 | 1 | 0 | 0 | 0 | 25837 |
| screen | 18 | 1868 | 795 | 1205 | 3528 | 62 |
| short_pass | 84 | 14268 | 5656 | 9636 | 24371 | 308 |
| long_pass | 62 | 3653 | 1344 | 2797 | 5489 | 65 |
| unknown | 0 | 2634 | 820 | 1254 | 1830 | 3329 |

## Prevent proxy checks

Precision/recall are against source annotations, not film-reviewed truth.

| Season | Fixed proxy | TP | FP | FN eligible | Prevent missing features | Precision | Recall all prevent |
|---|---|---:|---:|---:|---:|---:|---:|
| 2021 | rush<=3 | 43 | 2104 | 36 | 1 | 2.0% | 53.8% |
| 2021 | box<=4 | 74 | 1098 | 5 | 1 | 6.3% | 92.5% |
| 2021 | rush<=3,box<=4,DB>=6 | 42 | 116 | 31 | 7 | 26.6% | 52.5% |
| 2022 | rush<=3 | 47 | 1711 | 35 | 2 | 2.7% | 56.0% |
| 2022 | box<=4 | 76 | 981 | 8 | 0 | 7.2% | 90.5% |
| 2022 | rush<=3,box<=4,DB>=6 | 44 | 117 | 34 | 6 | 27.3% | 52.4% |

The explicit prevent labels cover only executed throws in this sample: no run, sack, or scramble has an explicit prevent label. Their absence is not proof that prevent was not called. These diagnostics use 2021 and 2022 separately but are retrospective, not fresh independent testing.

## FTN join and source agreement

FTN joins use game ID plus play ID with one-to-one assertions. The source parser validates integer counts; zero rushers is unavailable evidence, and values above 11 are rejected. Box comparisons below use observed values; disagreements do not establish which source is correct.

| Season | FTN matched / eligible | Box count disagreements | Heavy-box classification disagreements | Blitz with ≤4 rushers | ≥5 rushers with zero blitzers |
|---|---:|---:|---:|---:|---:|
| 2022 | 34,823 / 34,823 | 14,264 | 6,137 | 1,262 | 1,895 |
| 2023 | 34,969 / 34,969 | 11 | 5 | 891 | 440 |
| 2024 | 34,367 / 34,367 | 257 | 6 | 1,063 | 586 |

## Designed-run evidence

| Season | Designed runs | Charted blitz positives | Charted blitz zeros | Heavy-box evidence |
|---|---:|---:|---:|---:|
| 2021 | 13,567 | 0 | 0 | 5,417 |
| 2022 | 13,863 | 2 | 13,861 | 5,431 |
| 2023 | 13,546 | 0 | 13,546 | 5,283 |
| 2024 | 13,642 | 1 | 13,641 | 3,155 |

If run blitz zeros were trusted literally, the heavy-box runs in 2022–2024 could be assigned run-focused. This audit retains them as partial heavy-box evidence because a populated default does not establish absence of a called run blitz. Balanced versus prevent on remaining runs would still be unidentified.

## Failed-dropback offensive labels

| Season | Sacks | Sacks with unknown offensive call | Scrambles | Scrambles with unknown offensive call |
|---|---:|---:|---:|---:|
| 2021 | 1,305 | 1,305 | 899 | 899 |
| 2022 | 1,344 | 1,342 | 908 | 908 |
| 2023 | 1,450 | 1,446 | 1,041 | 1,040 |
| 2024 | 1,382 | 1,382 | 1,079 | 1,078 |

## Interpretation and limits

- No inferred prevent labels are assigned. Three fixed proxies are diagnostics, not selected classifiers.
- Standard later-provider coverage labels do not certify absence of prevent; prevent coverage is not comparable across eras.
- Run-focused is a heavy-box proxy, not verified intent. Positive pressure outranks heavy box; prevent outranks both.
- Run blitz zeros are not treated as negative evidence. Heavy-box runs retain partial evidence but lack complete defensive packages.
- Short/long categories are executed-throw proxies; missing intended calls on sacks/scrambles remain unknown unless a screen is charted.
- Screen flags on failed plays must be checked for provider defaults before interpreting absence as a called non-screen.
- Coverage/rush/route charting is retrospective. Neither successful joins nor populated fields prove controllable intended calls.
- Box threshold is OL+TE+1; OL+TE+0 and OL+TE+2 counts are retained as sensitivity checks in audit.json.
- No labels depend on yards gained, completion, sack outcome, score or time. Run/dropback family uses source action flags.
- Turnovers remain included. Penalty-flagged records and excluded special plays are omitted; no enforced yardage is modeled.
- No fitted transition model, out-of-sample predictive assessment, or independent film adjudication is claimed.

## Reproduce

```sh
uv run python scripts/mdp_optimized/audit_playcalls.py --download-ftn --raw-root /path/to/data/raw
```

The source manifest hashes the input files and label code. Downloads keep provenance sidecars.

Full per-play labels (local ignored artifact): `data/playcall-audit/labels.parquet`. All 164 explicit prevent examples, including source descriptions, are in `prevent-examples.csv`.

FTN Data via nflverse; FTN charting CC-BY-SA-4.0. Other sources retain their upstream terms.


## Fixed prevent classifier diagnostic

A depth-3 decision tree, minimum leaf 20, seed 42, trained on 2021 complete cases and checked on 2022. Inputs are box count, rusher count, defensive-back count, OL+TE count. No outcomes, clock, score, coverage-label or missingness predictors. No tuning on 2022.

| Fixed threshold | True positives | False positives | Precision | Recall all 2022 prevent |
|---|---:|---:|---:|---:|
| 0.1 | 50 | 175 | 22.2% | 59.5% |
| 0.25 | 46 | 98 | 31.9% | 54.8% |
| 0.5 | 0 | 0 | n/a | 0.0% |

Training: 19,149 records, 72 prevent. Check: 18,592 records, 77 prevent. Average precision 0.253; check prevalence 0.414%.

```text
|--- box <= 3.50
|   |--- rushers <= 3.50
|   |   |--- def_db <= 6.50
|   |   |   |--- weights: [33.00, 24.00] class: False
|   |   |--- def_db >  6.50
|   |   |   |--- weights: [16.00, 9.00] class: False
|   |--- rushers >  3.50
|   |   |--- weights: [46.00, 6.00] class: False
|--- box >  3.50
|   |--- def_db <= 6.50
|   |   |--- box <= 4.50
|   |   |   |--- weights: [976.00, 21.00] class: False
|   |   |--- box >  4.50
|   |   |   |--- weights: [17936.00, 2.00] class: False
|   |--- def_db >  6.50
|   |   |--- box <= 4.50
|   |   |   |--- weights: [20.00, 9.00] class: False
|   |   |--- box >  4.50
|   |   |   |--- weights: [50.00, 1.00] class: False
```

Leaf scores are training proportions, not calibrated probabilities. Predictive signal against old-provider annotations does not establish later-provider accuracy, run coverage, or film truth.
