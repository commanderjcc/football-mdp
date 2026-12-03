# Situational Prevent detection and transition support

The tracking-assisted screen found 14 of 18 charted Prevent calls on the chronological holdout. The old rule found 13 with fewer false positives. The new screen identifies plausible clips, including designed runs, but the holdout does not support replacing chart labels or treating its candidates as observed transition samples. Prevent remains a selectable defensive action in the reduced model specification. [Issue #36](https://github.com/commanderjcc/test-football-model/issues/36)

## Detector

The thresholds are fixed football heuristics with no fitted parameters or holdout tuning. In Q2 the situational gate opens in the last 90 seconds when the offense is at least 35 yards from the target end zone. In Q4 it opens in the last 120 seconds when the offense trails and is at least 25 yards out. Overtime is outside the screen.

- **Portable rule.** Require six or more defensive backs and a box of at most four defenders, or a box of five with a known rush count of at most four. An observed five or more rushers rules it out. Use valid NGS rush counts first and FTN rush counts when NGS is unavailable. The box and personnel come from NGS throughout. Rush counts are post-snap proxies for front commitment and zeros are treated as unavailable.
- **Tracking-assisted rule.** With a complete BDB snap, require at most four defenders within two longitudinal yards of the ball and no observed box larger than five. Require either the four-or-fewer box with six or more DBs, or at least two roster safeties 15 yards deep with a light box (at most five) or six or more DBs. Depth is measured toward the offense's target end zone from the ball at the snap. The portable rule covers plays without complete tracking.
- **Old comparison.** At most three BDB initial rushers, at most four NGS box defenders and at least six NGS DBs. The existing chart-derived labels and exclusive action mapper stay available. [Defensive-action study](../defensive-actions/results.md)

Context is allowed to construct a retrospective **label**. The transition kernel itself must exclude decision-context inputs such as the clock, score, down, yards to go and timeouts. Field position is allowed. These detectors use coverage-independent evidence, but provider differences, post-snap rush assignments and situational selection limit inference about the intended call.

## Chronological holdout

The evaluation uses the existing BDB 2022 release. Weeks 1–6 supply pooling outcomes and weeks 7–9 provide 42 held-out games and 4,823 clean snaps. PFF has a known Prevent status on 4,810 snaps, including 18 positives across 12 games. Each interval uses 2,000 game-bootstrap draws (seed 42), excluding draws where the corresponding denominator is zero. A missing prediction counts as a miss for full-cohort recall. The paired cohort is the original 2,885 snaps with all inputs to the old rule, including 17 positives.

| Reference cohort | Detector | TP / FP / FN | Precision (95% CI) | Recall (95% CI) |
| --- | --- | ---: | ---: | ---: |
| PFF, all known | Old | 13 / 15 / 5 | 46.4% (23.5–63.0) | 72.2% (42.9–92.9) |
| PFF, all known | Portable | 10 / 53 / 8 | 15.9% (4.6–29.2) | 55.6% (25.0–80.0) |
| PFF, all known | Tracking-assisted | 14 / 41 / 4 | 25.5% (12.2–39.4) | 77.8% (52.1–100) |
| PFF, old-rule complete | Old | 13 / 15 / 4 | 46.4% (23.5–63.0) | 76.5% (44.4–95.7) |
| PFF, old-rule complete | Portable | 10 / 53 / 7 | 15.9% (4.6–29.2) | 58.8% (26.3–81.8) |
| PFF, old-rule complete | Tracking-assisted | 14 / 38 / 3 | 26.9% (13.3–41.4) | 82.4% (61.5–100) |
| NGS, charted throws | Old | 10 / 18 / 2 | 35.7% (13.6–56.7) | 83.3% (50.0–100) |
| NGS, charted throws | Portable | 9 / 48 / 3 | 15.8% (3.7–29.2) | 75.0% (33.3–100) |
| NGS, charted throws | Tracking-assisted | 10 / 37 / 2 | 21.3% (6.8–37.5) | 83.3% (50.0–100) |

PFF is the primary reference. FTN supplies a rusher count and screen evidence, with no direct Prevent label in the FTN data. On 1,941 charted holdout runs, PFF has zero positives. Its labels disagree with the one portable candidate and all four tracking-assisted candidates, so run recall is undefined and the detections cannot validate that matchup. The aggregate JSON records denominator and assessment counts. [Results JSON](results.json)

## Season coverage

The season cohort includes clean regular-season and playoff runs and passes in the archived nflverse inputs. The 2022 archive has 271 regular-season games and 13 playoff games. Only the matched 2022 weeks 1–9 have tracking coverage. The portable column gives a common rule across seasons, with FTN available starting in 2022. The counts are inferred candidates, and their accuracy outside the BDB holdout is unmeasured.

| Season | Eligible snaps | Portable candidates (runs) | With tracking when available (runs) |
| --- | ---: | ---: | ---: |
| 2021 | 34,968 | 572 (12) | 572 (12) |
| 2022 | 34,712 | 455 (10) | 393 (15) |
| 2023 | 34,874 | 428 (8) | 428 (8) |
| 2024 | 34,254 | 453 (10) | 453 (10) |
| 2025 | 33,888 | 397 (15) | 397 (15) |

## Offense matchups and pooling

The BDB offensive action export supplies FTN screens and tracking-based pass depth. Designed runs combine interior and outside. Plays with unresolved offensive calls stay unknown. The table gives **snaps / games / usable physical endpoints**. Use of charted coverage and of detected coverage is counted independently. Endpoints follow the ordinary-play outcome extractor, which can leave an endpoint unresolved. [Offensive-action imputation export](../playcall-imputation/protocol.md)

| Offense | Development charted | Development detected | Holdout charted | Holdout detected |
| --- | ---: | ---: | ---: | ---: |
| Run | 0 / 0 / 0 | 4 / 3 / 4 | 0 / 0 / 0 | 4 / 4 / 4 |
| Screen | 1 / 1 / 1 | 3 / 3 / 3 | 2 / 2 / 2 | 3 / 3 / 3 |
| Short pass | 6 / 6 / 4 | 41 / 27 / 39 | 5 / 4 / 5 | 8 / 7 / 8 |
| Deep pass | 18 / 13 / 14 | 62 / 39 / 59 | 11 / 7 / 10 | 40 / 22 / 39 |
| Unknown | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 2 / 2 |

Pool development endpoint counts from charted Prevent with the empirical distribution for the same offensive action and field band against tracking-settled balanced zone. Add 50 times the donor probability to each observed joint event/gain-bin count and divide by the charted endpoint total plus 50. The prior contributes 84.7% to 100% of each estimate. The value 50 is a fixed sensitivity-study setting. An absent donor leaves a cell unresolved. These banded distributions are diagnostics for the endpoint law. A game-tree implementation needs legal endpoint support at the exact state and a full joint transition model.

**Run assumption from #20.** Restrict the run donor to tracking-settled balanced zone and an observed NGS box of at most five. The four bands have 13, 31, 49 and 18 donor endpoints respectively. Run × Prevent is entirely donor-based and the output marks it `assumption_only`. This keeps a solver integration able to identify the assumption. Detector-positive runs contribute no outcomes to the estimates. [Run evidence and assumption in #20](https://github.com/commanderjcc/test-football-model/issues/20)

The one-step sensitivity check lets the offense maximize and the defense minimize the chance of an offensive TD or normal gain of at least 15 yards. Across 25, 50 and 100 prior pseudo-plays, the offense response to Prevent stays short pass at 1–25 yards to goal and deep pass elsewhere. Compared with the balanced-zone prior, the one-step choice favors pooled Prevent in the first three bands and the prior at 76–99 yards to goal. Removing the light-box restriction from the Prevent run donor changes the estimated run risk in the 26–50 band from 12.9% to 4.8%, while leaving the choices unchanged under this utility. This is a descriptive two-defense comparison with a single endpoint utility. Full policy sensitivity across the game tree remains open.

## Reproduce

Use local copies of the archived nflverse PBP and participation Parquets (2021–2025), FTN charting Parquets (2022–2025), and BDB inputs in the offensive-action manifest. The player crosswalk download at the original URL has changed. This run explicitly used the newer crosswalk and the export records its hash. The same script also accepts the originally pinned crosswalk by omitting the option. [Offensive input manifest](../offensive-actions/inputs.json) · [Tracking sources](../tracking-rushers/results.md) · [Input hashes and export provenance](results.json)

```sh
uv run python scripts/mdp_optimized/export_bdb_playcall_labels.py offense \
  --checkout . --bdb-root /path/to/bdb-inputs \
  --player-crosswalk /path/to/nflverse_players.parquet \
  --output /tmp/prevent-local/offense.parquet
uv run python scripts/mdp_optimized/report_prevent_detection.py \
  --bdb-root /path/to/bdb-inputs --nflverse-root /path/to/nflverse-archives \
  --ftn-root /path/to/ftn-charting --offense-labels /tmp/prevent-local/offense.parquet \
  --output /tmp/prevent-local/results.json
```

The offense sidecar records the checkout SHA. BDB files and per-play exports stay local. [NFL/Kaggle competition rules](https://www.kaggle.com/competitions/nfl-big-data-bowl-2025/rules) · [nflverse data](https://nflverse.nflverse.com/#data) · [FTN license](https://creativecommons.org/licenses/by-sa/4.0/)
