# Timing-based sack and scramble labels

The December 3, 2026 owner decision for #55 sets call depth from the
time of the QB event. Use **2.5 seconds** for both sacks and scrambles.
A time below the threshold is short. A time at or above it is deep.
NFL Next Gen Stats and PFF use 2.5 seconds to define quick pressure.
Time to pressure and time to the QB event can differ.
[NFL Next Gen Stats](https://www.nfl.com/news/next-gen-stats-introduction-to-pressure-probability) ·
[PFF](https://www.pff.com/news/nfl-pff-grades-and-data-key-insights-for-every-nfl-week-6-game)

The closest observed proxy for designed depth is an eligible first-read
or designed-target throw under the [latent audit's provisional FTN mapping](latent-results.md).
With participation timing, the fitted deep share crosses the cohort's
overall deep share at 2.52 s for the 15-yard definition and 2.59 s for 20.
The BDB release-based crossings are 2.63 s and 2.69 s. The broader sample
crosses around 3 seconds and includes later reads and other throws whose
air yards can differ from the designed depth. These results support keeping
the 2.5-second convention for the designed-depth proxy.

### Throw time by observed air yards

| Throws | Source | Air-yard cut | N | Deep share | Short Q1 / median / Q3 (s) | Deep Q1 / median / Q3 (s) | Crossing (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Primary proxy | NGS | 15 | 28794 | 27.0% | 1.80 / 2.10 / 2.50 | 2.47 / 2.83 / 3.25 | 2.52 |
| Primary proxy | NGS | 20 | 28794 | 15.6% | 1.87 / 2.20 / 2.64 | 2.50 / 2.90 / 3.30 | 2.59 |
| Primary proxy | BDB | 15 | 3965 | 26.3% | 2.00 / 2.30 / 2.60 | 2.60 / 2.90 / 3.40 | 2.63 |
| Primary proxy | BDB | 20 | 3965 | 15.0% | 2.00 / 2.30 / 2.70 | 2.60 / 3.00 / 3.40 | 2.69 |
| All | NGS | 15 | 86204 | 21.6% | 2.00 / 2.44 / 3.01 | 2.60 / 3.04 / 3.60 | 2.90 |
| All | NGS | 20 | 86204 | 12.4% | 2.00 / 2.50 / 3.10 | 2.60 / 3.10 / 3.67 | 2.96 |
| All | BDB | 15 | 7234 | 22.3% | 2.10 / 2.60 / 3.10 | 2.60 / 3.10 / 3.60 | 2.99 |
| All | BDB | 20 | 7234 | 12.6% | 2.20 / 2.60 / 3.20 | 2.70 / 3.10 / 3.70 | 3.03 |

The crossing solves a one-variable logistic fit for the time where the
predicted deep share equals the observed share in that source and cohort.
Each source is fit separately. NGS covers the archived 2021–2025 data
and the primary proxy is charted in 2022–2024. BDB covers 2022 weeks 1–9.
Both samples require positive timing and known air yards and exclude known
screens and RPOs.

### Live-time validation against BDB

Run duration = 1.649 + 0.151 × nonnegative scramble yards (seconds, floored at zero).

| Comparison | N | Bias (s) | MAE (s) | RMSE (s) | Within 0.5 s | Different timing label |
| --- | --- | --- | --- | --- | --- | --- |
| Sacks, all overlap | 446 | +0.24 | 0.30 | 0.96 | 89.2% | 0.4% |
| Sacks, usable live time | 406 | +0.02 | 0.09 | 0.30 | 96.3% | 0.0% |
| Scrambles, held-out weeks | 313 | -0.00 | 0.85 | 1.12 | 34.5% | 8.3% |

The scramble fit uses BDB `run` events on scrambles with positive observed
run duration, excluding fumbles and laterals. Each week's validation prediction uses a fit on the other
eight weeks. The range of actual run paths at the same credited yardage
contributes to the remaining error. Sack error is live time minus tracked
sack time. Fumbles account for 40 of the 446 overlapping sacks and can
extend the play by several seconds. Only the timestamp fallback excludes
fumbles and laterals. BDB and participation still take precedence. Both feeds can rely on
shared NGS event marks, so this measures timing agreement.

### Timing-source coverage

| Season | Outcome | Total | Outside binary kernel | BDB | Participation | Live time | Prior |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | sack | 1305 | 0 | 0 | 0 | 0 | 1305 |
| 2021 | scramble | 899 | 0 | 0 | 0 | 0 | 899 |
| 2022 | sack | 1343 | 42 | 528 | 0 | 623 | 192 |
| 2022 | scramble | 908 | 29 | 378 | 0 | 477 | 53 |
| 2023 | sack | 1450 | 22 | 0 | 47 | 1195 | 208 |
| 2023 | scramble | 1041 | 25 | 0 | 81 | 911 | 49 |
| 2024 | sack | 1382 | 3 | 0 | 24 | 1150 | 208 |
| 2024 | scramble | 1079 | 10 | 0 | 11 | 1008 | 60 |
| 2025 | sack | 1344 | 0 | 0 | 28 | 1100 | 216 |
| 2025 | scramble | 1092 | 0 | 0 | 3 | 1012 | 77 |

Counts cover clean PBP sacks and scrambles, including 131 known screens
or RPOs with diagnostic labels outside the binary kernel. Prior fallback
totals for 2021–2025 were 2,204, 245, 257, 268, and 293. 2021 has no usable
dead-ball timestamps.

### Action-conditional rates and timing sensitivity

| Season | T (s) | Short sack | Deep sack | Short scramble | Deep scramble |
| --- | --- | --- | --- | --- | --- |
| 2021 | 2.0 | 6.2% | 5.7% | 4.3% | 3.9% |
| 2021 | 2.5 | 6.2% | 5.7% | 4.3% | 3.9% |
| 2021 | 3.0 | 6.2% | 5.7% | 4.3% | 3.9% |
| 2022 | 2.0 | 1.2% | 16.7% | 0.5% | 11.9% |
| 2022 | 2.5 | 1.3% | 16.7% | 0.8% | 11.4% |
| 2022 | 3.0 | 1.6% | 16.5% | 1.6% | 10.3% |
| 2023 | 2.0 | 1.3% | 17.7% | 0.5% | 13.2% |
| 2023 | 2.5 | 1.3% | 17.7% | 1.0% | 12.5% |
| 2023 | 3.0 | 1.8% | 17.3% | 1.8% | 11.4% |
| 2024 | 2.0 | 1.3% | 16.9% | 0.7% | 13.6% |
| 2024 | 2.5 | 1.4% | 16.9% | 1.2% | 13.0% |
| 2024 | 3.0 | 1.7% | 16.7% | 1.9% | 11.9% |
| 2025 | 2.0 | 1.2% | 16.9% | 0.6% | 14.4% |
| 2025 | 2.5 | 1.2% | 16.9% | 1.0% | 13.6% |
| 2025 | 3.0 | 1.4% | 16.8% | 1.9% | 12.2% |

The denominator is total weighted short or deep candidate mass at the
15-yard throw definition. Each numerator is the mass of that outcome
assigned to the same call. The comparison varies the timing threshold
by ±0.5 s while holding throw and prior weights fixed. No season reverses
either rate ordering within that range. Both rates are higher for deep
in 2022–2025, when timing covers most nonthrows. Both are higher for short
in 2021, when the rates depend entirely on the prior. Because the rule
uses the sack or scramble itself to allocate action mass, these rates
describe the allocation and cannot independently validate play-call intent.

### Reproduction

Run the [latent audit command](latent-results.md#reproduction-and-film-review).
Its final section prints these tables and its parquet export contains
the timing labels and source for each nonthrow. The raw BDB data stays in
the local input directory.
