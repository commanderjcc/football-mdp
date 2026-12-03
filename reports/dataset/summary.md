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
| ftn_screen | 0 | 1798 | 2106 | 1839 | 0 |
| imputed_depth | 0 | 680 | 300 | 113 | 0 |
| imputed_screen+latent_throw_evidence | 19301 | 0 | 0 | 0 | 17972 |
| imputed_screen+presnap_prior | 0 | 0 | 0 | 0 | 53 |
| latent_throw_evidence | 0 | 7062 | 6914 | 6164 | 0 |
| nonthrow_bdb_event | 0 | 906 | 0 | 0 | 0 |
| nonthrow_live_time | 0 | 1100 | 2106 | 2158 | 2112 |
| nonthrow_participation | 0 | 0 | 128 | 35 | 31 |
| presnap_prior | 2204 | 245 | 316 | 293 | 293 |
| primary_air_yards | 0 | 9168 | 9552 | 10121 | 0 |

## defense_label_source

| defense_label_source | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- |
| bdb_chart_or_tracking | 0 | 14871 | 0 | 0 | 0 |
| imputed_nonprevent | 34689 | 19526 | 34594 | 33989 | 33704 |
| situational_portable | 279 | 144 | 280 | 265 | 184 |
| situational_tracking | 0 | 171 | 0 | 0 | 0 |

## label_ctx_nonthrow_source

| label_ctx_nonthrow_source | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- |
| bdb_event | 0 | 906 | 0 | 0 | 0 |
| live_time | 0 | 1100 | 2106 | 2158 | 2112 |
| missing | 32764 | 32461 | 32383 | 31793 | 31452 |
| participation | 0 | 0 | 128 | 35 | 31 |
| prior | 2204 | 245 | 257 | 268 | 293 |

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
| run | prevent | 14.0 / 14 | 15.0 / 15 | 20.0 / 20 | 11.0 / 11 | 17.0 / 17 |
| run | aggressive | 7979.2 / 13449 | 8134.1 / 11225 | 7646.6 / 13432 | 6356.7 / 13520 | 6326.9 / 13410 |
| run | balanced_man | 910.5 / 13449 | 935.0 / 8215 | 996.6 / 13432 | 1110.2 / 13520 | 1266.4 / 13410 |
| run | balanced_zone | 4559.3 / 13449 | 4668.9 / 9942 | 4788.9 / 13432 | 6053.1 / 13520 | 5816.7 / 13410 |
| screen | prevent | 17.5 / 247 | 12.0 / 12 | 14.0 / 14 | 7.0 / 7 | 10.1 / 147 |
| screen | aggressive | 699.1 / 19054 | 711.8 / 1290 | 872.2 / 2092 | 667.0 / 1832 | 492.9 / 17878 |
| screen | balanced_man | 153.5 / 19054 | 132.0 / 1006 | 370.9 / 2092 | 390.0 / 1832 | 154.2 / 17878 |
| screen | balanced_zone | 1026.3 / 19054 | 942.2 / 1390 | 849.0 / 2092 | 775.0 / 1832 | 744.4 / 17878 |
| short | prevent | 177.7 / 265 | 170.9 / 227 | 132.4 / 170 | 139.4 / 175 | 98.2 / 152 |
| short | aggressive | 5629.6 / 21240 | 4626.4 / 10758 | 4371.2 / 14409 | 4038.6 / 13861 | 4470.5 / 18263 |
| short | balanced_man | 1905.0 / 21240 | 1538.1 / 9077 | 2434.7 / 14409 | 2770.7 / 13861 | 1945.8 / 18263 |
| short | balanced_zone | 6640.0 / 21240 | 5789.3 / 11389 | 5146.9 / 14409 | 4740.2 / 13861 | 6045.0 / 18263 |
| deep | prevent | 69.8 / 265 | 117.1 / 209 | 113.6 / 192 | 107.6 / 177 | 58.7 / 167 |
| deep | aggressive | 2056.6 / 21240 | 2659.9 / 8807 | 2591.6 / 12075 | 2407.1 / 11241 | 2322.9 / 20197 |
| deep | balanced_man | 620.7 / 21240 | 869.6 / 7410 | 1446.0 / 12075 | 1710.7 / 11241 | 922.9 / 20197 |
| deep | balanced_zone | 2509.2 / 21240 | 3389.7 / 9447 | 3079.5 / 12075 | 2969.7 / 11241 | 3195.4 / 20197 |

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
