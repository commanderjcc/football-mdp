# Prevent detection after film review

The default labeler uses the last **120 seconds** of Q2 or Q4, with a **15 yd** deep-safety threshold where tracking is available. The defense must lead in Q4. The wider window passes both limits in the declared selection rule and keeps the existing depth and score gates. [Working definition](../../docs/prevent-definition.md) · [Issue #36](https://github.com/commanderjcc/test-football-model/issues/36)

## Threshold grid

The grid varies only the window in both quarters (60, 90, 120 s), safety depth on the tracking tier (15 or 20 yd), and Q4 defense lead (any lead or 1–16 points). Q2 still requires the offense to be at least 35 yards out. Q4 still requires at least 25 yards. Complete tracking uses the same light line, box and initial-rush gates. Without tracking, the rule uses the same portable personnel, box and observed-rush gates.

- **Film** uses all 40 judged plays from 38 games, including 19 Prevent plays. The sample was enriched for particular looks and informed the prior thresholds, so this measures agreement on the reviewed sample. The two unknown verdicts are excluded. [Owner film labels](film-gold-labels.csv)
- **PFF** uses the 15,554 known labels in the historical clean BDB cohort from 2022 weeks 1–9 (136 games, 43 Prevent labels). PFF called five of the 11 film-confirmed Prevents in the BDB film sample. Both chart comparisons measure agreement with incomplete labels.
- **NGS** uses clean archive plays with known coverage. The 2021 cohort has 18,696 plays in 281 games and 76 PREVENT labels. The 2022 cohort has 18,679 plays in 284 games and 84 PREVENT labels. Treat precision against NGS as a lower bound on the charted cohort because NGS under-records Prevent. The 2021 reference was unused in earlier tuning of this heuristic and is the cleanest semi-independent check. The later provider has no PREVENT label from 2023 onward. [Issue #35](https://github.com/commanderjcc/test-football-model/issues/35)

Each reference cell shows precision / recall in percent, with 95% percentile intervals in brackets from 2,000 whole-game bootstrap draws. Abstentions count as no calls. Bootstrap draws with a zero denominator are excluded for that metric. The film intervals describe uncertainty within the reviewed sample. Confusion counts and bootstrap seed are in the [results JSON](film-results.json).

| Window | Depth | Q4 lead | Film precision / recall | PFF precision / recall | NGS 2021 precision / recall | NGS 2022 precision / recall |
| ---: | ---: | --- | --- | --- | --- | --- |
| 60 | 15 | Any | 87.5 [66.7–100.0] / 73.7 [50.0–92.9] | 22.9 [14.5–32.4] / 62.8 [46.2–77.1] | 31.9 [23.2–41.1] / 69.7 [58.0–80.0] | 24.2 [17.5–31.7] / 56.0 [43.7–67.1] |
| 60 | 15 | 1–16 | 86.7 [64.7–100.0] / 68.4 [43.8–88.9] | 22.9 [14.5–32.4] / 62.8 [46.2–77.1] | 33.3 [24.7–43.1] / 67.1 [55.6–77.6] | 24.6 [17.9–32.4] / 56.0 [43.7–67.1] |
| 60 | 20 | Any | 90.0 [66.6–100.0] / 47.4 [26.7–68.0] | 32.1 [20.4–46.0] / 58.1 [41.3–72.9] | 31.9 [23.2–41.1] / 69.7 [58.0–80.0] | 28.6 [20.7–37.2] / 54.8 [42.3–66.2] |
| 60 | 20 | 1–16 | 88.9 [62.5–100.0] / 42.1 [21.4–62.5] | 32.1 [20.4–46.0] / 58.1 [41.3–72.9] | 33.3 [24.7–43.1] / 67.1 [55.6–77.6] | 29.1 [21.2–37.8] / 54.8 [42.3–66.2] |
| 90 | 15 | Any | 82.4 [58.3–100.0] / 73.7 [50.0–92.9] | 19.1 [12.0–27.3] / 62.8 [46.2–77.1] | 26.2 [18.7–34.2] / 71.1 [60.2–81.0] | 20.7 [14.8–27.6] / 56.0 [43.7–67.1] |
| 90 | 15 | 1–16 | 81.2 [57.1–100.0] / 68.4 [43.8–88.9] | 19.3 [12.1–27.6] / 62.8 [46.2–77.1] | 27.4 [19.7–36.1] / 68.4 [56.9–78.7] | 21.0 [14.9–28.0] / 56.0 [43.7–67.1] |
| 90 | 20 | Any | 81.8 [54.5–100.0] / 47.4 [26.7–68.0] | 28.4 [17.6–41.5] / 58.1 [41.3–72.9] | 26.2 [18.7–34.2] / 71.1 [60.2–81.0] | 25.3 [18.1–33.2] / 54.8 [42.3–66.2] |
| 90 | 20 | 1–16 | 80.0 [50.0–100.0] / 42.1 [21.4–62.5] | 28.7 [17.8–42.0] / 58.1 [41.3–72.9] | 27.4 [19.7–36.1] / 68.4 [56.9–78.7] | 25.7 [18.5–33.7] / 54.8 [42.3–66.2] |
| 120 | 15 | Any | 82.4 [58.3–100.0] / 73.7 [50.0–92.9] | 16.0 [9.9–22.9] / 62.8 [46.2–77.1] | 22.9 [16.2–30.2] / 71.1 [60.2–81.0] | 17.3 [12.1–23.4] / 56.0 [43.7–67.1] |
| 120 | 15 | 1–16 | 81.2 [57.1–100.0] / 68.4 [43.8–88.9] | 16.5 [10.3–23.6] / 62.8 [46.2–77.1] | 23.7 [16.9–31.9] / 68.4 [56.9–78.7] | 17.9 [12.7–24.3] / 56.0 [43.7–67.1] |
| 120 | 20 | Any | 81.8 [54.5–100.0] / 47.4 [26.7–68.0] | 25.0 [15.4–36.5] / 58.1 [41.3–72.9] | 22.9 [16.2–30.2] / 71.1 [60.2–81.0] | 21.7 [15.2–29.2] / 54.8 [42.3–66.2] |
| 120 | 20 | 1–16 | 80.0 [50.0–100.0] / 42.1 [21.4–62.5] | 25.3 [15.6–36.7] / 58.1 [41.3–72.9] | 23.7 [16.9–31.9] / 68.4 [56.9–78.7] | 22.2 [15.6–29.8] / 54.8 [42.3–66.2] |

The rule prefers the widest window whose film precision is at least 75% and whose NGS 2021 precision is at least two thirds of the matching 60 s variant. Matching holds the Q4 lead gate and tracking depth fixed. Tracking depth has no effect on the 2021 portable cohort. All four 120 s variants passed. Keeping the existing depth and lead gates required the fewest changes. For that configuration, widening from 60 to 120 s added one film false positive and kept all 14 film true positives. NGS 2021 precision fell from 31.9% to 22.9% (28.3% relative), while recall rose from 69.7% to 71.1%. PFF and NGS 2022 recorded no additional true positives for this wider window.

### Calls by season

Counts include all eligible snaps with or without charted coverage. Run counts are in parentheses.

| Window | Depth | Q4 lead | 2021 | 2022 | 2023 | 2024 | 2025 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 60 | 15 | Any | 185 (7) | 227 (14) | 202 (15) | 202 (10) | 156 (16) |
| 60 | 15 | 1–16 | 172 (7) | 223 (14) | 200 (15) | 201 (10) | 155 (16) |
| 60 | 20 | Any | 185 (7) | 186 (8) | 202 (15) | 202 (10) | 156 (16) |
| 60 | 20 | 1–16 | 172 (7) | 182 (8) | 200 (15) | 201 (10) | 155 (16) |
| 90 | 15 | Any | 228 (9) | 264 (15) | 241 (19) | 233 (11) | 170 (17) |
| 90 | 15 | 1–16 | 212 (9) | 259 (15) | 239 (19) | 231 (11) | 169 (17) |
| 90 | 20 | Any | 228 (9) | 210 (9) | 241 (19) | 233 (11) | 170 (17) |
| 90 | 20 | 1–16 | 212 (9) | 205 (9) | 239 (19) | 231 (11) | 169 (17) |
| 120 | 15 | Any | 267 (13) | 315 (15) | 280 (20) | 265 (11) | 184 (17) |
| 120 | 15 | 1–16 | 248 (11) | 304 (15) | 278 (20) | 260 (11) | 183 (17) |
| 120 | 20 | Any | 267 (13) | 245 (9) | 280 (20) | 265 (11) | 184 (17) |
| 120 | 20 | 1–16 | 248 (11) | 238 (9) | 278 (20) | 260 (11) | 183 (17) |

## Support by season and matchup

Film-adjusted counts use the owner's verdict where known. BDB uses the existing offensive action export. Outside BDB, the support counts use the run/dropback split, FTN screen flags where available, and observed target depth split at 15 air yards on throws as a proxy for the short and deep pass actions. Missing offensive evidence stays unknown. The 2025 Big Data Bowl release covers the first nine weeks of the **2022** NFL season. FTN is available here for 2022–2024.

| Season | Eligible snaps | Complete tracking snaps | Default calls (runs) | Film-adjusted calls (runs) | Film-confirmed runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 34,968 | 0 | 267 (13) | 267 (13) | 0 |
| 2022 | 34,712 | 15,524 | 315 (15) | 317 (13) | 3 |
| 2023 | 34,874 | 0 | 280 (20) | 281 (21) | 2 |
| 2024 | 34,254 | 0 | 265 (11) | 264 (10) | 0 |
| 2025 | 33,888 | 0 | 184 (17) | 184 (17) | 1 |
| Total | 172,696 | 15,524 | 1,311 (76) | 1,313 (74) | 6 |

| Offense × Prevent | Archive default calls | Archive film-adjusted calls | BDB default snaps / games / endpoints | BDB film-confirmed snaps / games / endpoints |
| --- | ---: | ---: | ---: | ---: |
| Run | 76 | 74 | 8 / 7 / 8 | 3 / 3 / 3 |
| Screen | 33 | 34 | 6 / 6 / 6 | 1 / 1 / 1 |
| Short pass | 653 | 655 | 51 / 35 / 49 | 3 / 3 / 3 |
| Deep pass | 425 | 426 | 104 / 62 / 101 | 4 / 3 / 4 |
| Unknown | 124 | 124 | 2 / 2 / 2 | 0 / 0 / 0 |

Season-by-matchup snaps, games and physical endpoints are in the [results JSON](film-results.json).

## Pooling and held-out scoring

The updated labeler supplies development endpoints, with film verdicts overriding adjudicated plays. Pooling uses the same offense action and field-band cells, ordinary endpoints and tracking-settled balanced-zone donor. The run donor also requires an observed box of at most five. Leave-one-game-out scoring on BDB weeks 1–6 selected 100 pseudo-plays from the original grid, based on 104 pass endpoints in 56 games. BDB weeks 7–9 were held out from endpoint fitting. The detector thresholds had already seen the film-reviewed subset of those weeks.

Both predictions receive 1% uniform support for scoring. Loss is in nats per play. The paired 95% intervals use 2,000 whole-game bootstrap draws.

| Weeks 7–9 test cohort | Scored | Pooled | Donor only | Difference (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default positives, pass | 52 | 1.8854 | 1.9102 | -0.0248 (-0.0541 to +0.0057) |
| Film-confirmed, pass | 8 | 2.1949 | 2.1979 | -0.0030 (-0.0410 to +0.0264) |
| PFF positives, pass | 17 | 1.9904 | 2.0274 | -0.0370 (-0.1002 to +0.0201) |
| Default positives, run | 4 | 3.7144 | 3.7144 | +0.0000 (+0.0000 to +0.0000) |
| Film-confirmed, run | 3 | 4.2669 | 4.2669 | +0.0000 (+0.0000 to +0.0000) |
| PFF positives, run | 0 | — | — | — |

The held-out pass intervals include zero. The run models coincide in the scored cells because no development Prevent endpoint fell in those field bands. The descriptive refit includes six film-confirmed runs and four unreviewed BDB run candidates. Withholding each confirmed run's entire game scores 4.2544 pooled versus 4.2413 donor-only across six games. The run sample was selected and informed the labeler. Issue #36 keeps the kernel policy-sensitivity work open.

| Yards to goal | Refit run endpoints | Film-confirmed among them | Donor endpoints | Donor weight |
| --- | ---: | ---: | ---: | ---: |
| 1–25 | 0 | 0 | 18 | 100.0% |
| 26–50 | 2 | 2 | 47 | 98.0% |
| 51–75 | 4 | 0 | 65 | 96.2% |
| 76–99 | 4 | 4 | 25 | 96.2% |

## Reproduction

Use the local BDB files pinned by the [offensive action input manifest](../offensive-actions/inputs.json). The pinned `players.csv` and `player_play.csv` are available from the manifest sources. This run uses the current nflverse players release as an explicit crosswalk, with SHA-256 `ee12c12e17fdfceee85aeacf0131caf294fb58b1c2b2cadb9d491ebebbb08f6d`. It reproduces the previous offense export hash. The optional `--blinded` and `--local-key` arguments reproduce the historical 30-play list and its separate stratum key. [Historical blinded list](film-review-round-2.csv)

```sh
uv run python scripts/mdp_optimized/export_bdb_playcall_labels.py offense \
  --checkout . --bdb-root /path/to/bdb-inputs \
  --player-crosswalk /path/to/nflverse_players.parquet \
  --output /path/to/local/offense.parquet
uv run python scripts/mdp_optimized/report_prevent_film.py \
  --bdb-root /path/to/bdb-inputs --nflverse-root /path/to/nflverse-archives \
  --ftn-root /path/to/ftn-charting --offense-labels /path/to/local/offense.parquet \
  --gold reports/prevent-detection/film-gold-labels.csv \
  --output /path/to/local/film-results.json
```
