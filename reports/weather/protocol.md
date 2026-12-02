# Weather ablation protocol

## Round 1: game-level compass weather (fixed, already scored)

Fit on complete games from the archived nflverse 2021–2023 seasons. Score complete games from 2024 (regular season and postseason). This is a retrospective holdout. Reserve the 2025 season from feature selection and scoring. The study uses nflverse and venue coordinates. Big Data Bowl tracking is outside this comparison.

Use run and dropback plays with penalties, nullified or deleted records, kneels, spikes, tries, kickoffs, and actual kicks and punts removed. Keep sacks, scrambles and turnovers. Assign the broad action from source play type and dropback flags. Preserve unknown intended calls and missing physical labels. Score coarse observed endpoints using offensive TD, defensive TD or safety, turnover, sack, incomplete, or net offensive gains grouped as ≤0, 1–4, 5–9 and ≥10 yards, in that precedence order. Account for unscored plays separately.

The control uses broad action, yards to the goal line, and their interaction, with fixed linear hinges at 10, 25, 50 and 75 yards. Fit a fixed L2-regularized multinomial logistic model (C=1, maximum 500 iterations). The weather model adds temperature, wind speed, compass components, rain, snow, and geometric sun at the archived play timestamp. Interact weather with action using separate feature columns by action. Use training-only standardization for the weather columns and a separate knownness flag for optional components. Missing values take the training center inside the model and remain unknown in the input contract. No tuning or per-feature selection on the holdout.

For the primary comparison fit and score both models on the same exposed, weather-covered cohort (outdoor or open roof, known temperature and wind speed, known action/field/outcome). Also fit and score both models with stadium-ID indicators on the same rows at venues present in the fit split and score their difference. Venue indicators account for persistent venue-level differences, and weather effects can still track team, opponent, season schedule or other factors. Score average negative log likelihood in nats per play and the paired difference with a 95% percentile interval from 2,000 game-cluster bootstrap resamples (seed 20241201). Require an upper confidence limit below zero in both comparisons before considering integration. Also report all-cohort availability, exposed support and missing outcomes, disagreement of independently supplied numeric and text fields, wind directional resolution, and sensitivity of geometric sun angles to a 15-minute time shift. These diagnostics do not establish forecasting accuracy or identify causal weather effects.

## Round 2: snap-time, field-relative weather (written before scoring the 2024 holdout)

Round 1 failed its rule. Round 2 responds to the owner's review on PR #15 and issue #18. The splits, cohort filters, outcome, control, classifier, standardization, knownness flags, action interaction, bootstrap and seed are all unchanged from round 1. No feature, threshold or tolerance below may be changed after the holdout is scored.

**Inputs.**
- *Snap weather.* Each venue maps to its nearest IEM ASOS station that has a 1-minute archive covering the study period, within 40 km. International venues map to the nearest METAR station. A play takes the 1-minute wind speed, direction and temperature nearest its UTC `time_of_day`, within ±2 minutes. Failing that, it takes the nearest routine or special METAR within ±60 minutes. Otherwise the value is unknown. Precipitation type (rain, snow, none) follows the same order: the 1-minute precipitation identifier within ±2 minutes, otherwise METAR present-weather groups within ±60 minutes. Unidentified, sensor-state and missing codes stay unknown. The 15-minute precipitation total ending at the snap minute is known only when at least 12 of those 15 minutes report. The resolution used is recorded per play.
- *Field axis.* The compass bearing of the field's long axis comes from the minimum-area rectangle of the OpenStreetMap `leisure=pitch` outline (American football first, soccer or rugby at international venues). It is spot-checked against imagery or published values.
- *Attack direction.* The official gamebook's statements "X elects to defend the north/south/east/west goal" (first half, then third quarter) give each team's end. Teams switch ends after quarters 1 and 3. The compass word picks the nearer end of the measured axis, and it must be within 67.5° of it. Overtime is unknown. BDB 2025 `playDirection` (2022 weeks 1–9) is a consistency check only, not an input.

**Features (the "snap_field_relative" block).**
- Snap temperature and wind speed.
- Sign-free |along-field| and |cross-field| wind.
- Signed headwind along the offense's attack bearing (negative means tailwind). It is unknown where the direction is unknown.
- Rain now, snow now, and 15-minute precipitation.
- Glare: sun elevation above 0° and at most 20°, and within 30° of either end of the field axis.

**Primary rule.** On the round 1 exposed cohort (identical rows), fit and score the control and the control plus the snap block, without and with stadium indicators. Integration requires the snap block's upper 95% game-cluster limit to be below zero in both comparisons. The round 1 game-level compass block is re-scored on the same rows as a reference arm, not as a second chance.

**Roof switch (secondary).** On all plays with resolved exposure (exposed or sheltered), the snap block is multiplied by an exposed indicator. The indicator is also a column. Dome or closed roofs therefore carry no outdoor weather. This is reported against the control on the same rows. It does not alter the primary rule.

**Reported diagnostics.**
- Coverage by season: resolution used, axis, gamebook parse, attack-direction and headwind coverage, glare support, and rain/snow plays and games.
- Station-time offsets.
- Gamebook label-to-axis offsets.
- Agreement with BDB `playDirection`.
- A pinned manifest of IEM URL patterns, stations, retrieval dates and file hashes.

Station weather is measured off site and within a tolerance of the snap. It does not describe in-bowl wind. Weather × offensive action (#18 item 5) waits for PR #16 and is out of scope here.
