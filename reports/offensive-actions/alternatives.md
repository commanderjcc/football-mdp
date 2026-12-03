# Issue #19 labeling alternatives

> **2026-12-02** · This change collapsed the five-action vocabulary to four. The MDP actions are `run`, `screen`, `short_pass`, and `long_pass` (deep pass). BDB run direction and design remain available as research attributes. The recorded results below use the original vocabulary. [PR #53](https://github.com/commanderjcc/test-football-model/pull/53)

> **2026-12-03** · Superseded rules (PR #69): known RPOs now map to `run` regardless of the quarterback's read, keeping their actual outcomes (#39). FTN-flagged screens that end in a sack or scramble stay `screen` (#37). Sacks and scrambles otherwise use the timing rule in [pass-depth.md](../../docs/pass-depth.md). Statements below that RPOs abstain or stay unknown, or that labels follow the post-snap result, describe the earlier labeler. FTN screen-flag counts here cover the BDB 2022 weeks 7–9 holdout (188 sacks, 132 scrambles, none flagged). The six sacks and two scrambles in `pass-depth.md` cover the clean 2021–2025 cohort.

None of the no-tracking pass-depth methods beats tracked receiver depth on held-out throws. The route-and-formation classifier comes closest (balanced accuracy 0.614 vs 0.641), and its mean P(long) matches the deep share, so it is the fallback for sacks without tracking. Typical route depth separates deep throws poorly. The designed run concept agrees with the nflverse gap rule much more often than BDB run location does. RPOs labeled by what happened, and scrambles labeled by skill-player depth, are now covered with an RPO flag kept.

Rules, fits and decision rules were written before viewing these holdout results. [Protocol](protocol.md#issue-19-alternatives-added-after-the-tracked-depth-holdout) Machine-readable output: [metrics](alternatives-metrics.json). Weeks 1–6 fit everything, and weeks 7–9 score it once.

## Pass depth on throws: (a) typical route depth and (b) classifier

Held-out scored throws are 2,146 non-RPO, non-FTN-screen throws with an nflverse pass length across 42 games (437 deep). Abstentions count as misses. Differences are against the tracked label, with paired game-bootstrap 95% intervals.

| Method | Agrees with nflverse | Minus tracked, points | Deep called long | Short called short | Balanced acc. | AUC | Agrees with tracked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tracked receiver depth (PR #16) | 1,295 (60.3%) | — | 280 (64.1%) | 1,015 (59.4%) | 0.641 | 0.700 | — |
| (b) Route + formation classifier, P ≥ 0.20 | 1,329 (61.9%) | +1.6 [−1.2, 4.3] | 264 (60.4%) | 1,065 (62.3%) | 0.614 | 0.658 | 1,389/2,093 |
| (a) Typical depth, mean ≥ 11.6 yd | 1,538 (71.7%) | +11.3 [8.0, 14.5] | 138 (31.6%) | 1,400 (81.9%) | 0.567 | 0.619 | 1,323/2,093 |
| (a) Typical depth, max ≥ 9.1 yd | 747 (34.8%) | −25.4 [−28.4, −22.7] | 399 (91.3%) | 348 (20.4%) | 0.558 | 0.573 | 1,133/2,093 |
| Route-vote candidate | 878 (40.9%) | −19.4 [−22.6, −16.3] | 145 (33.2%) | 733 (42.9%) | 0.605 | — | 926/1,320 |
| Always short | 1,709 (79.6%) | +19.3 [16.6, 21.9] | 0 | 1,709 | 0.500 | — | — |

Typical depths, the median air yards of targeted development routes, run from −3 yards (SCREEN) and 0 (FLAT) to 22 (GO). [Metrics](alternatives-metrics.json) The mean score mostly calls short, which raises raw agreement but catches only 32% of deep throws. The max score calls long whenever any CORNER, GO, POST or WHEEL is run, which is most plays. Neither reaches the 0.60 balanced accuracy the protocol required for a sack fallback.

The classifier's mean P(long) on held-out throws is 0.189, against an observed deep share of 0.204. It does not beat the tracked label (0.614 vs 0.641 balanced accuracy, raw agreement within the interval). It does reach 0.60, so it is offered for sacks without tracking or to split each sack between short and long by probability.

## Pass depth on sacks

Held-out non-RPO, non-FTN-screen sacks number 180. The tracked label gives 85 long, 85 short and 10 unknown. Sacks have no thrown depth, so agreement with the tracked label is the only comparison.

| Method | Long | Short | Unknown | Agrees with tracked |
| --- | ---: | ---: | ---: | ---: |
| (b) Classifier, P ≥ 0.20 | 79 | 101 | 0 | 108/170 (63.5%) |
| (a) Typical depth, mean | 50 | 130 | 0 | 117/170 (68.8%) |
| (a) Typical depth, max | 149 | 31 | 0 | 105/170 (61.8%) |
| Route-vote candidate | 49 | 58 | 73 | 71/101 (70.3%) |

The classifier's expected count of long sacks is 35.9 of 180 (mean P(long) 0.199). It is higher on tracked-long sacks than on tracked-short ones (0.241 vs 0.162). The tracked label calls half of the sacks long, the classifier about a fifth. The gap reflects the tracked label measuring sacks at 3.2 s, when routes have developed further than at most short throws' crossing.

## (c) Designed run concept

On 1,555 held-out non-RPO runs, the concept mapping labels 616 interior and 509 outside and leaves 430 unknown (MAN, PULL LEAD, UNDEFINED or missing). That covers 1,125 runs (72.3%), above the protocol's 70% bar.

| Comparison | Agree | Game 95% interval |
| --- | ---: | ---: |
| Concept vs BDB run location | 639/1,125 (56.8%) | 52.8–60.8% |
| Concept vs nflverse gap rule | 825/1,124 (73.4%) | 70.1–76.8% |
| BDB run location vs nflverse gap rule | 921/1,553 (59.3%) | — |

The designed concept and the realized location often differ: 279 of 447 OUTSIDE ZONE runs end inside by BDB location, as in development. TRICK runs end outside 59 times out of 62. MAN runs split 104 inside and 172 outside, which supports leaving them unknown. The concept label is offered as the designed-run alternative, with location kept beside it. Neither provider records the call, so these agreements describe charting conventions, not accuracy.

## (d) RPOs by post-snap result

All 597 held-out RPOs keep the RPO flag, and 587 now get an action. The 378 handoffs and keepers become 238 interior and 140 outside runs. The 205 throws become 71 screens, 114 short, 17 long and 3 unknown. The 8 sacks become 1 long, 6 short and 1 unknown, and the 6 scrambles stay unknown under this labeler. On 134 non-screen RPO throws, the tracked label agrees with nflverse on 114 (85.1%) and catches 7 of 14 deep throws (balanced accuracy 0.707). RPO throws are mostly quick, so a flagged RPO pass will usually be short.

## (e) Scrambles by skill-player depth

Averaging every tracked offensive WR, TE, RB and FB at the scramble time point gives a label for all 126 held-out non-RPO scrambles: 31 long and 95 short. Of these, 95 are measured at the 3.2 s cap (28 long, 67 short) and 31 at an earlier scramble start (3 long, 28 short). On plays where route runners are known, the proxy label agrees with the route-runner label on 2,203/2,466 held-out throws and sacks (89.3%), including 145/170 sacks (85.3%), above the 80% bar. Development agreement was 88.6% overall and 85.2% on sacks. The proxy includes blockers, so it leans short. Early scrambles also truncate routes.

## Decision

- Short/long on throws: keep tracked receiver depth.
- Sacks: use the tracked label where tracking exists. Use the classifier's P(long) where it does not, or to split a sack between short and long. Typical route depth is not recommended.
- Interior/outside: the concept label is available as the designed-run alternative to location for 72% of runs.
- RPOs: label by post-snap result with the RPO flag kept.
- Scrambles: label by skill-player depth.

Limits: one season's first nine weeks, 42 holdout games, and nflverse thrown depth as the only pass truth. The classifier is a small linear model with no tuning. No method here observes the coach's call.
