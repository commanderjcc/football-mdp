# Core scrimmage dataset

Generated from the local source snapshots by the dataset CLI.

## Cohort

| Season | Split | Games | Snaps | Known event and endpoint | Live time known |
| --- | --- | --- | --- | --- | --- |
| 2021 | train | 285 | 34968 | 34948 | 0 |
| 2022 | train | 284 | 34712 | 34690 | 30732 |
| 2023 | train | 285 | 34874 | 34855 | 33339 |
| 2024 | validation | 285 | 34254 | 34242 | 32786 |
| 2025 | test | 285 | 33888 | 33873 | 31882 |

## offense_label_source

| offense_label_source | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- |
| designed_run | 13463 | 13753 | 13452 | 13531 | 13427 |
| ftn_screen | 0 | 1496 | 1891 | 1596 | 0 |
| imputed_screen+latent_throw_evidence | 19301 | 0 | 0 | 0 | 17972 |
| imputed_screen+presnap_prior | 0 | 0 | 0 | 0 | 53 |
| known_rpo | 0 | 1053 | 562 | 369 | 0 |
| latent_throw_evidence | 0 | 7062 | 6914 | 6164 | 0 |
| nonthrow_bdb_event | 0 | 875 | 0 | 0 | 0 |
| nonthrow_live_time | 0 | 1068 | 2069 | 2146 | 2112 |
| nonthrow_participation | 0 | 0 | 125 | 35 | 31 |
| presnap_prior | 2204 | 237 | 309 | 292 | 293 |
| primary_air_yards | 0 | 9168 | 9552 | 10121 | 0 |

## defense_label_source

| defense_label_source | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- |
| bdb_chart_or_tracking | 0 | 14801 | 0 | 0 | 0 |
| imputed_nonprevent | 34689 | 19596 | 34594 | 33989 | 33704 |
| situational_portable | 279 | 144 | 280 | 265 | 184 |
| situational_tracking | 0 | 171 | 0 | 0 | 0 |

## label_ctx_nonthrow_source

| label_ctx_nonthrow_source | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- |
| bdb_event | 0 | 906 | 0 | 0 | 0 |
| live_time | 0 | 1100 | 2106 | 2158 | 2112 |
| missing | 32764 | 32469 | 32390 | 31794 | 31452 |
| participation | 0 | 0 | 128 | 35 | 31 |
| prior | 2204 | 237 | 250 | 267 | 293 |

## outcome

| outcome | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- |
| complete | 11594 | 11178 | 11394 | 11066 | 10689 |
| defense_td | 54 | 62 | 62 | 44 | 46 |
| fumble_lost | 200 | 201 | 221 | 195 | 189 |
| incomplete | 6319 | 6250 | 6248 | 5915 | 6058 |
| interception | 405 | 384 | 380 | 360 | 353 |
| missing | 6 | 7 | 5 | 3 | 4 |
| offense_td | 1394 | 1291 | 1278 | 1367 | 1360 |
| run | 12922 | 13202 | 12925 | 12956 | 12885 |
| sack | 1218 | 1253 | 1348 | 1300 | 1256 |
| safety | 4 | 10 | 11 | 11 | 9 |
| scramble | 852 | 874 | 1002 | 1037 | 1039 |

## next_state_status

| next_state_status | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- |
| complete | 0 | 30472 | 33150 | 32630 | 31673 |
| missing_live_time | 34619 | 3931 | 1521 | 1440 | 1974 |
| unknown_event | 6 | 7 | 5 | 3 | 4 |
| unknown_turnover_endpoint | 13 | 14 | 14 | 8 | 10 |
| unsupported_period | 329 | 288 | 180 | 171 | 227 |
| untimed_down | 1 | 0 | 4 | 2 | 0 |

## Weight validation

| Season | Maximum offense sum error | Maximum defense sum error | Joint mass |
| --- | --- | --- | --- |
| 2021 | 2.22e-16 | 3.33e-16 | 34968.000 |
| 2022 | 0 | 3.33e-16 | 34712.000 |
| 2023 | 0 | 3.33e-16 | 34874.000 |
| 2024 | 0 | 3.33e-16 | 34254.000 |
| 2025 | 2.22e-16 | 3.33e-16 | 33888.000 |

All weights are finite and lie in [0, 1].

## Offense × defense support

Each cell reports weighted snap mass / snaps with positive mass.

| Offense | Defense | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- | --- |
| run | prevent | 14.0 / 14 | 16.0 / 16 | 20.0 / 20 | 11.0 / 11 | 17.0 / 17 |
| run | aggressive | 5502.6 / 13449 | 6112.7 / 10881 | 5708.9 / 13994 | 3389.0 / 13889 | 2794.3 / 13410 |
| run | balanced_man | 1662.9 / 13449 | 1819.7 / 9017 | 1940.7 / 13994 | 2428.5 / 13889 | 2333.9 / 13410 |
| run | balanced_zone | 6283.5 / 13449 | 6857.6 / 11422 | 6344.4 / 13994 | 8071.5 / 13889 | 8281.8 / 13410 |
| screen | prevent | 17.2 / 247 | 11.0 / 11 | 14.0 / 14 | 7.0 / 7 | 10.2 / 147 |
| screen | aggressive | 610.8 / 19054 | 558.5 / 1080 | 769.3 / 1877 | 551.3 / 1589 | 412.9 / 17878 |
| screen | balanced_man | 143.6 / 19054 | 119.3 / 893 | 172.1 / 1877 | 160.5 / 1589 | 137.3 / 17878 |
| screen | balanced_zone | 860.6 / 19054 | 807.1 / 1196 | 935.6 / 1877 | 877.3 / 1589 | 622.7 / 17878 |
| short | prevent | 177.9 / 265 | 170.9 / 227 | 132.4 / 170 | 139.4 / 175 | 98.2 / 152 |
| short | aggressive | 5685.0 / 21240 | 4321.4 / 10265 | 4221.7 / 14087 | 3973.3 / 13743 | 4514.9 / 18263 |
| short | balanced_man | 1933.5 / 21240 | 1490.5 / 8792 | 1833.6 / 14087 | 1874.3 / 13743 | 1959.1 / 18263 |
| short | balanced_zone | 6758.0 / 21240 | 5592.3 / 10989 | 5647.8 / 14087 | 5613.9 / 13743 | 6152.2 / 18263 |
| deep | prevent | 70.0 / 265 | 117.1 / 209 | 113.6 / 192 | 107.6 / 177 | 58.5 / 167 |
| deep | aggressive | 2071.4 / 21240 | 2549.1 / 8279 | 2550.0 / 11743 | 2388.8 / 11119 | 2331.7 / 20197 |
| deep | balanced_man | 633.3 / 21240 | 886.3 / 7102 | 982.8 / 11743 | 1042.7 / 11119 | 928.1 / 20197 |
| deep | balanced_zone | 2544.0 / 21240 | 3282.4 / 9016 | 3487.3 / 11743 | 3618.0 / 11119 | 3235.1 / 20197 |

## Candidate feature missingness

| Column | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- |
| field_band | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| yards_offense | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| yards_defense | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| epa_offense | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| epa_defense | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| success_offense | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| success_defense | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| dominance_for | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| dominance_against | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| dominance_home_advantage | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| implied_for | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| implied_against | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| sack_offense | 38.5% | 39.6% | 38.6% | 39.5% | 39.6% |
| sack_defense | 38.5% | 39.6% | 38.6% | 39.5% | 39.6% |
| turnover_offense | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| turnover_defense | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| explosive_offense | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| explosive_defense | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| offense_side | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| surface_type | 0.0% | 2.1% | 12.3% | 0.7% | 0.3% |
| roof_status | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| weather_exposure | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| temperature_f | 29.2% | 30.4% | 32.0% | 34.6% | 33.0% |
| wind_mph | 29.2% | 30.4% | 32.0% | 34.6% | 33.0% |
| wind_from_east_mph | 39.7% | 34.0% | 32.3% | 36.5% | 34.1% |
| wind_from_north_mph | 39.7% | 34.0% | 32.3% | 36.5% | 34.1% |
| rain_reported | 39.7% | 44.2% | 44.2% | 47.9% | 46.9% |
| snow_reported | 42.5% | 49.5% | 49.1% | 48.6% | 48.6% |
| sun_east | 29.2% | 30.4% | 31.6% | 34.6% | 32.7% |
| sun_north | 29.2% | 30.4% | 31.6% | 34.6% | 32.7% |
| sun_up | 29.2% | 30.4% | 31.6% | 34.6% | 32.7% |
| snap_temperature_f | 32.9% | 33.2% | 35.5% | 38.4% | 100.0% |
| snap_wind_mph | 32.9% | 33.2% | 35.5% | 38.4% | 100.0% |
| along_wind_mph | 35.4% | 35.2% | 37.7% | 38.4% | 100.0% |
| cross_wind_mph | 35.4% | 35.2% | 37.7% | 38.4% | 100.0% |
| headwind_mph | 35.9% | 35.8% | 38.0% | 38.8% | 100.0% |
| rain_now | 32.5% | 31.0% | 31.6% | 35.1% | 100.0% |
| snow_now | 32.5% | 31.0% | 31.6% | 35.1% | 100.0% |
| precip_in_15min | 40.0% | 46.5% | 45.9% | 57.7% | 100.0% |
| glare | 31.7% | 32.5% | 33.8% | 34.6% | 32.7% |
| wind_resolution | 29.2% | 30.4% | 31.6% | 34.6% | 32.7% |
| precip_resolution | 29.2% | 30.4% | 31.6% | 34.6% | 32.7% |
