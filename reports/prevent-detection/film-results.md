# Prevent detection after film review

The default Prevent labeler now uses the tracking screen on snaps with complete alignment and the portable screen elsewhere. Both look at the last 60 seconds of Q2 or Q4. On the 40 judged plays, the revised labeler returned 14 true positives and two false positives. The thresholds were informed by these same labels, so the precision and recall below are retrospective. The fresh 30-play list is for the next independent film review. [Issue #36](https://github.com/commanderjcc/test-football-model/issues/36) · [Blinded review list](film-review-round-2.csv)

## Rules

- In Q2 the offense must be at least 35 yards out. In Q4 it must be trailing and at least 25 yards out. These gates carry over from the original screens.
- The portable tier accepts seven or more DBs, or six DBs with a box of at most four. An observed count of five or more rushers vetoes the call. It uses valid NGS rush counts first and FTN where available. Missing rush counts can still leave a usable personnel and box decision.
- The tracking tier keeps the alignment screen from the earlier study. It allows up to four defenders within two longitudinal yards of the ball and requires either dime personnel with a four-or-fewer box or two roster safeties at least 15 yards deep with a light-box or dime look. An observed box above five or a known BDB initial rush count above four vetoes the call. Four initial rushers are allowed.
- The old light-box rule and the first-generation portable and tracking screens are retained for comparison. The old rule requires a complete BDB initial rush count of at most three, a box of at most four and six or more DBs. [Original study](results.md)

Clock, score and alignment construct the retrospective label. The endpoint estimates condition on field band and the two actions.

## Film and PFF agreement

The owner reviewed 12 tracking-era disagreements and 30 later blinded plays. Two blinded plays had unknown verdicts and are excluded from scoring. Both reviewed sets are deliberately enriched for particular looks. The sample split shows results by collection method and tracking availability. Both sets informed the rule. Precision on these samples does not estimate precision across the league.

| Film sample | Detector | Assessed | TP / FP / FN / TN | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| All 40 | Old light box | 9 | 2 / 0 / 17 / 21 | 100% | 10.5% |
| All 40 | Original portable | 40 | 8 / 8 / 11 / 13 | 50.0% | 42.1% |
| All 40 | Original tracking with fallback | 40 | 15 / 9 / 4 / 12 | 62.5% | 78.9% |
| All 40 | Revised portable | 40 | 7 / 1 / 12 / 20 | 87.5% | 36.8% |
| All 40 | Revised default | 40 | 14 / 2 / 5 / 19 | 87.5% | 73.7% |
| BDB disagreements, 12 | Old light box | 9 | 2 / 0 / 9 / 1 | 100% | 18.2% |
| BDB disagreements, 12 | Original portable | 12 | 2 / 0 / 9 / 1 | 100% | 18.2% |
| BDB disagreements, 12 | Original tracking with fallback | 12 | 9 / 1 / 2 / 0 | 90.0% | 81.8% |
| BDB disagreements, 12 | Revised portable | 12 | 1 / 0 / 10 / 1 | 100% | 9.1% |
| BDB disagreements, 12 | Revised default | 12 | 8 / 1 / 3 / 0 | 88.9% | 72.7% |
| Blinded, 28 judged | Old light box | 0 | 0 / 0 / 8 / 20 | — | 0% |
| Blinded, 28 judged | Original portable and tracking fallback | 28 | 6 / 8 / 2 / 12 | 42.9% | 75.0% |
| Blinded, 28 judged | Revised portable and default | 28 | 6 / 1 / 2 / 19 | 85.7% | 75.0% |

Abstentions count as no call in the confusion matrix. On the BDB subset the old rule missed seven film positives outright and abstained on two more. The two misses in the blinded set both had five DBs and six in the box in the portable inputs. [Owner film labels](film-gold-labels.csv)

PFF called five of 11 confirmed Prevent plays in the 12 BDB disagreements and called the one film negative correctly. It missed all three film-confirmed runs in that subset. The table uses PFF as a secondary comparison on 4,810 plays with a known PFF label in the full weeks 7–9 cohort. The JSON includes game-bootstrap intervals.

| Detector | TP / FP / FN vs. PFF | Precision | Recall |
| --- | ---: | ---: | ---: |
| Old light box | 13 / 15 / 5 | 46.4% | 72.2% |
| Original portable | 10 / 53 / 8 | 15.9% | 55.6% |
| Original tracking with fallback | 14 / 41 / 4 | 25.5% | 77.8% |
| Revised portable | 10 / 16 / 8 | 38.5% | 55.6% |
| Revised default | 13 / 25 / 5 | 34.2% | 72.2% |

## Support by season and matchup

The film-adjusted counts replace revised calls with the owner's verdict where available. Outside the BDB cohort, offensive support uses run versus dropback, FTN screen flags where available and observed target depth split at 15 air yards on throws. Those depth splits are proxies for the short and deep pass actions. Missing offensive evidence stays unknown. BDB uses the existing offensive action export. Tracking was rerun on the 2025 Big Data Bowl release, which covers the first nine weeks of the **2022** NFL season. FTN is available here for 2022–2024.

| Season | Eligible snaps | Complete tracking snaps | Revised calls (runs) | Film-adjusted calls (runs) | Film-confirmed runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 34,968 | 0 | 185 (7) | 185 (7) | 0 |
| 2022 | 34,712 | 15,524 | 227 (14) | 230 (13) | 3 |
| 2023 | 34,874 | 0 | 202 (15) | 203 (16) | 2 |
| 2024 | 34,254 | 0 | 202 (10) | 201 (9) | 0 |
| 2025 | 33,888 | 0 | 156 (16) | 156 (16) | 1 |
| Total | 172,696 | 15,524 | 972 (62) | 975 (61) | 6 |

| Offense × Prevent | Archive revised calls | Archive film-adjusted calls | BDB revised snaps / games / endpoints | BDB film-confirmed snaps / games / endpoints |
| --- | ---: | ---: | ---: | ---: |
| Run | 62 | 61 | 8 / 7 / 8 | 3 / 3 / 3 |
| Screen | 22 | 23 | 4 / 4 / 4 | 1 / 1 / 1 |
| Short pass | 461 | 463 | 33 / 26 / 31 | 3 / 3 / 3 |
| Deep pass | 339 | 340 | 75 / 50 / 72 | 4 / 3 / 4 |
| Unknown | 88 | 88 | 0 / 0 / 0 | 0 / 0 / 0 |

Season-by-matchup snaps, games and physical endpoints are in the aggregate results. [Results JSON](film-results.json)

## Pooling and held-out scoring

Pooling retains the same offense action and field-band cells, ordinary endpoints and tracking-settled balanced-zone donor. The run donor also requires an observed box of at most five. Revised positives supply development endpoints and are excluded from the donor. Leave-one-game-out scoring on BDB weeks 1–6 selected 100 pseudo-plays on the original grid (72 pass endpoints in 43 games). BDB weeks 7–9 were held out from endpoint fitting. Detector thresholds had already seen the film-reviewed subset of those weeks.

Both predictions receive 1% uniform support for scoring. Loss is in nats per play. The same 2,000 game-bootstrap draws provide the interval for pooled minus donor loss.

| Weeks 7–9 test cohort | Scored | Pooled | Donor only | Difference (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Revised positives, pass | 35 | 1.8097 | 1.8242 | −0.0145 (−0.0461 to +0.0189) |
| Film-confirmed, pass | 8 | 2.1998 | 2.1957 | +0.0042 (−0.0455 to +0.0416) |
| PFF positives, pass | 17 | 2.0156 | 2.0211 | −0.0056 (−0.0519 to +0.0367) |
| Revised positives, run | 4 | 3.7144 | 3.7144 | 0 |
| Film-confirmed, run | 3 | 4.2669 | 4.2669 | 0 |
| PFF positives, run | 0 | — | — | — |

The pass comparisons leave the value of pooling uncertain. The run models coincide in the scored cells because no development Prevent endpoint fell in those field bands. A descriptive refit includes all six film-confirmed runs as well as four unreviewed BDB run candidates. The refit uses film verdicts where available. An exploratory check that withholds each confirmed run's entire game scores 4.2544 pooled versus 4.2413 donor-only across six games. That comparison uses film-informed thresholds and a selected run sample.

| Yards to goal | Refit run endpoints | Film-confirmed among them | Donor endpoints | Donor weight |
| --- | ---: | ---: | ---: | ---: |
| 1–25 | 0 | 0 | 18 | 100% |
| 26–50 | 2 | 2 | 47 | 98.0% |
| 51–75 | 4 | 0 | 65 | 96.2% |
| 76–99 | 4 | 4 | 25 | 96.2% |

## Next film round and reproduction

The list contains 30 unique plays and excludes all 42 previous review IDs, including the two unknowns. It is shuffled across revised positives, in-window negatives and plays on both sides of the time cutoff. Six revised positives are runs, and Q2 and Q4 are both represented at the window edges. The separate stratum key is local. [Blinded review list](film-review-round-2.csv)

Use the local BDB input files in the offensive action manifest. The pinned `players.csv` and `player_play.csv` were recovered from the manifest source. The export used the alternate nflverse player crosswalk with SHA-256 `d21d58a500efeb485842352e567ef9c9bd46476c0d4184642de668aa2062f05f`. [Input manifest](../offensive-actions/inputs.json)

```sh
uv run python scripts/mdp_optimized/export_bdb_playcall_labels.py offense \
  --checkout . --bdb-root /path/to/bdb-inputs \
  --player-crosswalk /path/to/nflverse_players.parquet \
  --output /path/to/local/offense.parquet
uv run python scripts/mdp_optimized/report_prevent_film.py \
  --bdb-root /path/to/bdb-inputs --nflverse-root /path/to/nflverse-archives \
  --ftn-root /path/to/ftn-charting --offense-labels /path/to/local/offense.parquet \
  --gold reports/prevent-detection/film-gold-labels.csv \
  --output /path/to/local/film-results.json --blinded /path/to/local/film-review-round-2.csv \
  --local-key /path/to/local/round-2-key.csv
```
