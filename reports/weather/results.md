# Weather feature evidence

The weather contract supports temperature, wind speed and compass direction, reported rain and snow, and geometric sun position. The fixed 2024 comparison fails the declared integration criterion. Retain the field/action baseline for the next model phase.

## Retrospective holdout

The protocol was written before fitting. Fit 2021–2023 complete games and score 2024 complete games, including postseason. The comparison covers ordinary runs and dropbacks, excludes penalty-flagged and nullified records, deleted plays, kneels/spikes, tries, kickoffs, actual punts and kicks. Broad action comes from source action/dropback flags. Intended interior/outside, screen and pass-depth calls remain unresolved in this input contract. Outcome labels describe observed results.

The control uses action-specific linear field-position hinges. One fixed L2 multinomial classifier adds the weather block. C=1 and maximum 500 iterations were fixed, with training-only standardization and optional-feature missingness flags. Every score below compares exactly matched plays. The target has nine coarse endpoints. Offensive TD takes precedence over defensive TD/safety, turnover, sack, incomplete and yard-gain bins. A lost fumble on a sack retains the turnover endpoint. The nine-category score provides a bounded validation probe for feature value.

| Comparison | Fit plays / games | 2024 plays / games | Control NLL | Weather NLL | Weather − control | Game-cluster 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exposed | 72,845 / 595 | 22,471 / 187 | 1.547661 | 1.548311 | +0.000651 | [−0.000379, +0.001904] |
| Exposed with stadium indicators | 72,845 / 595 | 22,342 / 186 | 1.548171 | 1.549769 | +0.001599 | [+0.000534, +0.002916] |

NLL is nats/play, lower is better. Paired percentile intervals use 2,000 game-cluster bootstrap draws, seed 20241201. The venue comparison includes stadium indicators in both models and restricts holdout venues to those observed in training, removing the São Paulo game (129 plays). It accounts for persistent venue differences while weather may still track season, teams, opponents and scheduling. Both upper interval limits had to be below zero for integration. Neither clears that rule.

## Availability and measurement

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

## Sun inputs and provenance

The coordinate lookup covers 31 historical exposed venues, keyed by stadium ID, including neutral and international sites. Coordinates were read from Wikidata P625 and checked against each matching Wikipedia article's coordinate display to within 0.001° per axis on 2026-12-01. Venue names, the 2021–2024 archive's stadium IDs and the article identities were checked together. The lookup keeps the historical Nashville and Buffalo sites, using their historical venue identity. Coordinates are rounded to five decimals, without claiming survey precision. Wikidata structured data is CC0. The curated lookup is checked in with each entity ID. Full third-party responses remain outside Git. [Wikidata data access and licensing](https://www.wikidata.org/wiki/Wikidata:Data_access)

The pure-Python sun calculation implements NOAA's fractional-year equation-of-time and declination approximation. Coordinates plus an offset-aware timestamp yield true-north azimuth and geometric elevation. Missing/naive times and missing coordinates return unknown. The study accepts fully dated ISO UTC/offset play timestamps within one calendar day of the game date, supporting games that cross UTC midnight. Nighttime solar-vector features equal zero while the geometric elevation remains available. Geometric sun position describes the sky location. Clouds and stadium structures can block it. [NOAA equations](https://gml.noaa.gov/grad/solcalc/solareqns.PDF)

An independent calculation check used Astral 3.2 with refraction disabled at all 31 lookup coordinates, days 1/15 in Jan, Feb, Sep, Oct, Nov and Dec 2024, and UTC hours 0/3/17/20/23 (1,860 positions). Absolute azimuth differences had median 0.186°, p90 0.425° and maximum 1.035°. Elevation differences had median 0.214°, p90 0.434° and maximum 0.527°. A 15-minute timestamp shift on held-out exposed plays changes azimuth by median 3.286° / p90 5.108° / maximum 12.594°, and elevation by median 2.131° / p90 2.839° / maximum 3.374°. This is a sensitivity exercise with a chosen timing perturbation. The archive provides no measured timestamp-error distribution.

nflreadr documents weather as a string that stays constant during a game, PFR roof/temp/wind, Eastern kickoff start_time, and UTC time_of_day. The archived time_of_day values contain dates and UTC offsets. The study uses those timestamps. Game weather and observed play timestamps are retrospective inputs with no decision-time availability guarantee. A future live caller may supply a known scheduled/live instant and verified coordinates to the sun helper, and must supply a timestamped weather observation to establish known-before-snap availability. [PBP dictionary](https://nflreadr.nflverse.com/articles/dictionary_pbp.html)

The four no-cost nflverse PBP archive SHA-256 values and coordinate-lookup hash are in results.json. Existing archive sidecars identify their release URLs and mark actual original retrieval time unknown. PBP owners' terms apply. nflverse's MIT software license does not license NFL data. Raw PBP and downloaded third-party responses stay outside Git. [PBP releases](https://github.com/nflverse/nflverse-data/releases/tag/pbp) · [nflverse data notice](https://nflverse.nflverse.com/)

## Reproduce

From the repository root with the archived PBP files available locally.

```sh
uv sync --locked --python 3.12
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python -m football_transition.mdp_optimized.weather.nflverse_game_weather_study --raw-root /path/to/data/raw
uv run --locked ruff check .
uv run --locked pytest
```

The source emits aggregate evidence only. The environment and weather-specific regression checks cover exposure suppression, unknown/calm distinction, precipitation parsing, source precedence, compass conversion, UTC conversion, cohort exclusions and missing solar inputs.
