# Weather feature evidence

Neither weather block passes the declared integration rule on the 2024 holdout. Round 2 replaces one weather string per game with snap-time station observations and measures wind against the field and the offense. It is worse than the field/action control, not better. Retain the field/action baseline for the next model phase.

## Round 2: snap-time, field-relative weather

The [protocol](protocol.md) (round 2 section) was written before the holdout was scored. Splits, cohort, outcome, control, classifier and bootstrap are unchanged from round 1.

| Comparison (2024 holdout) | Fit plays / games | 2024 plays / games | Control NLL | Block NLL | Block − control | Game-cluster 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exposed, snap field-relative block | 72,845 / 595 | 22,471 / 187 | 1.547661 | 1.549372 | +0.001712 | [+0.000719, +0.002700] |
| Exposed, round 1 game-level compass block (reference) | 72,845 / 595 | 22,471 / 187 | 1.547661 | 1.548311 | +0.000651 | [−0.000379, +0.001904] |
| Exposed + stadium indicators, snap block | 72,845 / 595 | 22,342 / 186 | 1.548171 | 1.550126 | +0.001955 | [+0.000860, +0.003069] |
| Exposed + stadium indicators, round 1 block (reference) | 72,845 / 595 | 22,342 / 186 | 1.548171 | 1.549769 | +0.001599 | [+0.000534, +0.002916] |
| Roof switch: exposed + sheltered, snap block gated by exposure | 104,487 / 851 | 34,367 / 285 | 1.547563 | 1.548979 | +0.001416 | [+0.000729, +0.002100] |

NLL is nats/play, lower is better. Intervals come from 2,000 paired game-cluster bootstrap draws (seed 20241201). Integration required the snap block's upper limit below zero in both exposed comparisons. Both intervals lie entirely above zero, so the added block hurts held-out likelihood. The roof-switch arm, which multiplies the block by an exposed indicator so that domes and closed roofs carry no outdoor weather, also loses.

The snap block has nine inputs, each crossed with run/dropback and given a knownness flag:
- Station temperature and wind speed.
- Sign-free |along-field| and |cross-field| wind.
- Signed headwind along the offense's attack bearing.
- Rain now, snow now, and 15-minute precipitation.
- Glare: sun up but at most 20° high, and within 30° of either end of the field axis.

One reading of the result is that a nine-category endpoint over all runs and dropbacks is a weak target for weather. Wind should mostly affect deep passes and kicks, which this target doesn't separate. Weather × offensive action (#18 item 5) waits for PR #16 and is not tested here.

### Coverage by season (exposed plays)

| Season | Plays / games | Wind: 1-min / METAR / unknown | Precip type: 1-min / METAR / unknown | 15-min precip known | Field axis known | Attack bearing known | Headwind known | Rain-now plays (games) | Snow-now plays (games) | Glare plays |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 24,824 / 202 | 18,162 / 5,385 / 1,277 | 19,686 / 3,991 / 1,147 | 21,051 | 23,948 | 23,730 | 22,503 | 1,057 (24) | 424 (13) | 400 |
| 2022 | 24,221 / 198 | 18,362 / 4,914 / 945 | 17,358 / 6,663 / 200 | 18,621 | 23,497 | 23,305 | 22,360 | 1,394 (31) | 646 (9) | 353 |
| 2023 | 23,923 / 196 | 17,549 / 5,006 / 1,368 | 16,271 / 7,652 / 0 | 18,921 | 23,158 | 23,020 | 21,678 | 2,037 (37) | 378 (9) | 424 |
| 2024 | 22,471 / 187 | 13,623 / 7,558 / 1,290 | 12,394 / 9,925 / 152 | 14,520 | 22,471 | 22,334 | 21,048 | 965 (27) | 509 (11) | 298 |

- *Time matching.* 1-minute matches lie a median 0.25 minutes (maximum 2) from the play's `time_of_day`. METAR fallbacks lie a median 12–14 minutes (maximum 60) away.
- *Unknown wind.* Plays where neither source reports within tolerance stay unknown. This covers sensor gaps and empty windows.
- *Rain and snow support.* Snap-level observation finds rain at 24–37 games and snow at 9–13 games per season. The game-level text found 5 rain and 3 snow games in 2024.
- *Headwind.* It is unknown where the attack bearing is unknown: overtime, and venues without a field axis. Calm wind gives zero headwind regardless of direction.

### Sources and checks

**Minute weather.**
- *Source.* [IEM ASOS 1-minute archive](https://mesonet.agron.iastate.edu/request/asos/1min.phtml), with [IEM ASOS/METAR](https://mesonet.agron.iastate.edu/request/download.phtml) as fallback. These are NOAA/NCEI observations, free and with no key.
- *Station mapping.* Each US venue maps to the nearest station with a 1-minute archive covering 2021–2025, within 40 km. The distance is in `venues.csv` and ranges from 1.2 km (BAL→DMH) to 24.4 km (PHO→DVT). International venues use the nearest METAR station: EDDF, EDDM, EGWU, EGLC, MMMX, SBGR.
- *Fetching and pinning.* Each exposed game's play-time window ±60 minutes was fetched once per source on 2026-12-02. That is 1,549 files; 130 1-minute and 11 METAR windows came back empty, and those plays fall back to METAR or stay unknown. [iem_manifest.csv](iem_manifest.csv) pins each file's station, row count, SHA-256 and retrieval date. [field_relative_results.json](field_relative_results.json) has the URL patterns and a combined hash. Raw downloads stay in the ignored `data/` directory.
- *Precipitation codes.* The 1-minute precipitation identifier codes NP/R/S. Unidentified (P), sensor-state (?n) and missing codes stay unknown. A METAR with no present-weather group reports no rain or snow, and UP (unknown precipitation) stays unknown. The nearest observation decides, so an older known code never replaces it. An unknown nearest 1-minute code falls through to METAR, and an unknown nearest METAR stays unknown.
- *Caveat.* Airport stations sit 1–24 km from the field, outside the bowl, so they do not measure in-stadium wind.

**Field orientation.**
- *Method.* Each field's long axis is the long side of the minimum-area rectangle around its [OpenStreetMap](https://www.openstreetmap.org/copyright) `leisure=pitch` outline (ODbL), fetched via Overpass. American football pitches come first. International venues use the soccer pitch, which shares the axis. `venues.csv` records each OSM way ID.
- *Buffalo.* The 2021–2024 Bills stadium is no longer in current OSM, and the venue coordinate now holds its replacement. Its axis uses OSM as mapped on 2024-06-01 at the old site (121.9°).
- *Imagery checks.* Satellite imagery (Esri World Imagery) matches BAL 110°, MIA 122°, CIN 141°, BUF 122°, PIT 155°, WAS 119°, JAX 16° and PHO 148°. The known north–south fields also match: Soldier Field, Lambeau, Mile High, Lincoln Financial, Raymond James, Tottenham and Azteca. Wembley matches east–west.
- *Unverified.* DAL (68.8°, 3 open-roof games) could not be checked because the imagery shows the roof closed.
- *Unknown.* ATL, HOU and IND have no pitch outline in OSM, only building outlines. Their 21 open-roof games keep an unknown axis rather than a building-shape guess.

**Offense direction.**
- *Absent sources.* nflverse play-by-play has no attack direction. BDB `playDirection` covers only sampled seasons: 2022 weeks 1–9 locally, and the BDB 2026 Kaggle release has 2023 pass plays behind competition terms.
- *Gamebooks.* The public [NFL GSIS gamebooks](https://www.nflgsis.com/) state "X elects to defend the <compass> goal" at the start of each half. The gamebooks for all 786 outdoor or open-roof games downloaded and parsed with both halves, and every named team matched the game. Each venue's crews use one consistent label pair, north/south or east/west.
- *From labels to bearings.* A label selects the nearer end of the measured axis. Across 1,530 labels with an axis, it lies a median 20° and at most 50° from that end. Teams switch ends after quarters 1 and 3, and overtime stays unknown.
- *BDB check.* Against BDB 2025 `playDirection` on 10,302 matched 2022 plays (90 games, 24 venues), a single left/right mapping per venue reproduces 10,194 plays (98.95%). The misses come from two Carolina games whose second-half gamebook statement disagrees with tracking in Q3–Q4. That puts the observed second-half error rate in this sample at about 2% of games. BDB was used only as this check.
- *Licensing.* Gamebook PDFs and BDB data stay outside Git. The parsed labels are hashed in the results JSON.

### Reproduce

```sh
uv sync --locked --python 3.12
uv run --locked python -m football_transition.mdp_optimized.weather.osm_field_orientation   # field axes (Overpass)
uv run --locked python -m football_transition.mdp_optimized.weather.asos_minute_weather     # station mapping
uv run --locked python -m football_transition.mdp_optimized.weather.gamebook_attack_direction --game-ids <ids.txt>
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python -m \
  football_transition.mdp_optimized.weather.field_relative_wind_study --raw-root data/raw --fetch --bdb <bdb2025 dir>
```

Before running the study, place the pinned nflverse `games.csv` (nfldata commit 4791dad) at `data/weather/nflverse_games.csv`.

## Round 1: game-level compass weather

### Retrospective holdout

The protocol was written before fitting. Fit 2021–2023 complete games and score 2024 complete games, including postseason. The comparison covers ordinary runs and dropbacks, excludes penalty-flagged and nullified records, deleted plays, kneels/spikes, tries, kickoffs, actual punts and kicks. Broad action comes from source action/dropback flags. Intended interior/outside, screen and pass-depth calls remain unresolved in this input contract. Outcome labels describe observed results.

The control uses action-specific linear field-position hinges. One fixed L2 multinomial classifier adds the weather block. C=1 and maximum 500 iterations were fixed, with training-only standardization and optional-feature missingness flags. Every score below compares exactly matched plays. The target has nine coarse endpoints. Offensive TD takes precedence over defensive TD/safety, turnover, sack, incomplete and yard-gain bins. A lost fumble on a sack retains the turnover endpoint. The nine-category score provides a bounded validation probe for feature value.

| Comparison | Fit plays / games | 2024 plays / games | Control NLL | Weather NLL | Weather − control | Game-cluster 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exposed | 72,845 / 595 | 22,471 / 187 | 1.547661 | 1.548311 | +0.000651 | [−0.000379, +0.001904] |
| Exposed with stadium indicators | 72,845 / 595 | 22,342 / 186 | 1.548171 | 1.549769 | +0.001599 | [+0.000534, +0.002916] |

NLL is nats/play, lower is better. Paired percentile intervals use 2,000 game-cluster bootstrap draws, seed 20241201. The venue comparison includes stadium indicators in both models and restricts holdout venues to those observed in training, removing the São Paulo game (129 plays). It accounts for persistent venue differences while weather may still track season, teams, opponents and scheduling. Both upper interval limits had to be below zero for integration. Neither clears that rule.

### Availability and measurement

The full physical cohort has 104,866 plays / 854 games in fit and 34,367 plays / 285 games in holdout. All have field and coarse outcome labels. The 2024 cohort retains 1,382 sacks, 1,079 scrambles and 631 interception/lost-fumble records. Its 187 exposed games have 22,471 plays, while 98 sheltered games have 11,896 plays.

| Exposed field | Fit games / plays | 2024 games / plays |
| --- | ---: | ---: |
| Temperature | 595 / 72,845 | 187 / 22,471 |
| Wind speed | 595 / 72,845 | 187 / 22,471 |
| Noncalm compass direction | 528 / 64,660 | 181 / 21,724 |
| Rain report status | 491 / 60,121 | 149 / 17,906 |
| Snow report status | 454 / 55,567 | 147 / 17,669 |
| Geometric sun | 596 / 72,968 | 187 / 22,471 |

Direction is missing for calm or unrecognized bearings. The holdout contains one explicit calm game, five rain-positive games and three snow-positive games. A restricted clear/cloudy/fair/overcast description supplies a dry-sky proxy for 144 holdout games. Missing descriptions, vague temperatures and forecast/negated precipitation wording stay unknown. A positive rain report alone supplies no snow-absence label, and a snow shower supplies no rain-absence label. These game summaries have no per-snap precipitation intensity or independent dry-condition validation. Rare snow support limits inference.

Numeric PFR temperature and wind via nflverse take precedence, with parsed NFL weather text as a documented fallback. Their disagreement is measurable. In 2024, 13/182 paired temperature values disagree (maximum 8°F), and 9/182 paired wind speeds disagree (maximum 7 mph). In 2021–2023, temperature disagrees on 228/456 pairs (median absolute 0.5°F, p90 4°F, maximum 21°F) and wind on 268/451 (median 1 mph, p90 5 mph, maximum 16 mph). These are disagreement diagnostics between reports. Ground-truth instrument uncertainty and publication timestamps are unavailable. The wind vector combines numeric-source speed with text-source bearing where both are available.

Roof statuses dome/closed suppress all outdoor field measurements, retaining sheltered exposure. Open/outdoors permit exposure. Conflicting indoor text with an outdoor roof status gives unknown exposure. Three fit games (379 plays) have unresolved exposure. These rules preserve missing values instead of treating an indoor or absent observation as calm/dry.

Wind bearing is meteorological **from**, degrees clockwise from true north with 16 compass sectors (22.5° steps and a nominal quantization half-width of 11.25°). Sun bearing points **toward** the sun. Compass components have global east/north axes. Field-relative bearings require a separately verified offense heading at that snap. The contract supplies a conversion helper, and this archive supplies no such verified heading. End-zone choice, quarter switches, local stadium channeling, partial-roof shade and roof openings remain unresolved.

### Sun inputs and provenance

The coordinate lookup covers 31 historical exposed venues, keyed by stadium ID, including neutral and international sites. Coordinates were read from Wikidata P625 and checked against each matching Wikipedia article's coordinate display to within 0.001° per axis on 2026-12-01. Venue names, the 2021–2024 archive's stadium IDs and the article identities were checked together. The lookup keeps the historical Nashville and Buffalo sites, using their historical venue identity. Coordinates are rounded to five decimals, without claiming survey precision. Wikidata structured data is CC0. The curated lookup is checked in with each entity ID. Full third-party responses remain outside Git. [Wikidata data access and licensing](https://www.wikidata.org/wiki/Wikidata:Data_access)

The pure-Python sun calculation implements NOAA's fractional-year equation-of-time and declination approximation. Coordinates plus an offset-aware timestamp yield true-north azimuth and geometric elevation. Missing/naive times and missing coordinates return unknown. The study accepts fully dated ISO UTC/offset play timestamps within one calendar day of the game date, supporting games that cross UTC midnight. Nighttime solar-vector features equal zero while the geometric elevation remains available. Geometric sun position describes the sky location. Clouds and stadium structures can block it. [NOAA equations](https://gml.noaa.gov/grad/solcalc/solareqns.PDF)

An independent calculation check used Astral 3.2 with refraction disabled at all 31 lookup coordinates, days 1/15 in Jan, Feb, Sep, Oct, Nov and Dec 2024, and UTC hours 0/3/17/20/23 (1,860 positions). Absolute azimuth differences had median 0.186°, p90 0.425° and maximum 1.035°. Elevation differences had median 0.214°, p90 0.434° and maximum 0.527°. A 15-minute timestamp shift on held-out exposed plays changes azimuth by median 3.286° / p90 5.108° / maximum 12.594°, and elevation by median 2.131° / p90 2.839° / maximum 3.374°. This is a sensitivity exercise with a chosen timing perturbation. The archive provides no measured timestamp-error distribution.

nflreadr documents weather as a string that stays constant during a game, PFR roof/temp/wind, Eastern kickoff start_time, and UTC time_of_day. The archived time_of_day values contain dates and UTC offsets. The study uses those timestamps. Game weather and observed play timestamps are retrospective inputs with no decision-time availability guarantee. A future live caller may supply a known scheduled/live instant and verified coordinates to the sun helper, and must supply a timestamped weather observation to establish known-before-snap availability. [PBP dictionary](https://nflreadr.nflverse.com/articles/dictionary_pbp.html)

The four no-cost nflverse PBP archive SHA-256 values and coordinate-lookup hash are in results.json. Existing archive sidecars identify their release URLs and mark actual original retrieval time unknown. PBP owners' terms apply. nflverse's MIT software license does not license NFL data. Raw PBP and downloaded third-party responses stay outside Git. [PBP releases](https://github.com/nflverse/nflverse-data/releases/tag/pbp) · [nflverse data notice](https://nflverse.nflverse.com/)

### Reproduce

From the repository root with the archived PBP files available locally.

```sh
uv sync --locked --python 3.12
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python -m football_transition.mdp_optimized.weather.nflverse_game_weather_study --raw-root /path/to/data/raw
uv run --locked ruff check .
uv run --locked pytest
```

The source emits aggregate evidence only. The environment and weather-specific regression checks cover exposure suppression, unknown/calm distinction, precipitation parsing, source precedence, compass conversion, UTC conversion, cohort exclusions and missing solar inputs.
