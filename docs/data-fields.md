# Cached dataset fields

This inventory describes a snapshot of the local caches. See the [modeling guide](data.md) for data timing and cohort rules.

Categorical lists enumerate every distinct non-null value in the named cache files. Quoted strings preserve spelling and spaces. `""` is an empty string. Missing % counts nulls. Numeric fields show the observed range, and binary and selected ordinal fields list their values. A new season or upstream revision can introduce levels absent from this snapshot.

## NFL team codes

`"ARI"`, `"ATL"`, `"BAL"`, `"BUF"`, `"CAR"`, `"CHI"`, `"CIN"`, `"CLE"`, `"DAL"`, `"DEN"`, `"DET"`, `"GB"`, `"HOU"`, `"IND"`, `"JAX"`, `"KC"`, `"LA"`, `"LAC"`, `"LV"`, `"MIA"`, `"MIN"`, `"NE"`, `"NO"`, `"NYG"`, `"NYJ"`, `"PHI"`, `"PIT"`, `"SEA"`, `"SF"`, `"TB"`, `"TEN"`, `"WAS"`

## Play-by-play

372 fields. Cache files — `play_by_play_2021.parquet` (49,922 rows), `play_by_play_2022.parquet` (49,434 rows), `play_by_play_2023.parquet` (49,665 rows), `play_by_play_2024.parquet` (49,492 rows), `play_by_play_2025.parquet` (48,771 rows), `play_by_play_2026.parquet` (26,394 rows).

| Field | Arrow type | Timing for a dropback forecast | Missing | Levels or range | Description |
| --- | --- | --- | ---: | --- | --- |
| `play_id` | double | Key / grouping | 0.0% | Identifier or entity label (5,162 observed) | Numeric play id that when used with game_id and drive provides the unique identifier for a single play. |
| `game_id` | string | Key / grouping | 0.0% | Identifier or entity label (1,575 observed) | Ten digit identifier for NFL game. |
| `old_game_id` | string | Key / grouping | 0.0% | Identifier or entity label (1,575 observed) | Legacy NFL game ID. |
| `home_team` | string | Before snap | 0.0% | [NFL team codes](#nfl-team-codes) | String abbreviation for the home team. |
| `away_team` | string | Before snap | 0.0% | [NFL team codes](#nfl-team-codes) | String abbreviation for the away team. |
| `season_type` | string | Before snap | 0.0% | `"POST"`, `"REG"` | 'REG' or 'POST' indicating if the game belongs to regular or post season. |
| `week` | int32 | Before snap | 0.0% | `1` to `22` | Season week. |
| `posteam` | string | Before snap | 5.5% | [NFL team codes](#nfl-team-codes) | String abbreviation for the team with possession. |
| `posteam_type` | string | Before snap | 5.5% | `"away"`, `"home"` | String indicating whether the posteam team is home or away. |
| `defteam` | string | Before snap | 5.5% | [NFL team codes](#nfl-team-codes) | String abbreviation for the team on defense. |
| `side_of_field` | string | Before snap | 7.2% | `"50"`, `"ARI"`, `"ATL"`, `"BAL"`, `"BUF"`, `"CAR"`, `"CHI"`, `"CIN"`, `"CLE"`, `"DAL"`, `"DEN"`, `"DET"`, `"GB"`, `"HOU"`, `"IND"`, `"JAX"`, `"KC"`, `"LA"`, `"LAC"`, `"LV"`, `"MIA"`, `"MIN"`, `"NE"`, `"NO"`, `"NYG"`, `"NYJ"`, `"PHI"`, `"PIT"`, `"SEA"`, `"SF"`, `"TB"`, `"TEN"`, `"WAS"` | String abbreviation for which team's side of the field the team with possession is currently on. |
| `yardline_100` | double | Before snap | 7.1% | `1.0` to `99.0` | Numeric distance in the number of yards from the opponent's endzone for the posteam. |
| `game_date` | string | Before snap | 0.0% | Structured value or free text (347 observed) | Date of the game. |
| `quarter_seconds_remaining` | double | Before snap | 0.0% | `0.0` to `900.0` | Numeric seconds remaining in the quarter. |
| `half_seconds_remaining` | double | Before snap | 0.0% | `0.0` to `1800.0` | Numeric seconds remaining in the half. |
| `game_seconds_remaining` | double | Before snap | 0.0% | `0.0` to `3600.0` | Numeric seconds remaining in the game. |
| `game_half` | string | Before snap | 0.0% | `"Half1"`, `"Half2"`, `"Overtime"` | String indicating which half the play is in, either Half1, Half2, or Overtime. |
| `quarter_end` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator for whether or not the row of the data is marking the end of a quarter. |
| `drive` | double | Key / grouping | 1.1% | Identifier or entity label (35 observed) | Numeric drive number in the game. |
| `sp` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator for whether or not a score occurred on the play. |
| `qtr` | double | Before snap | 0.0% | `1.0`, `2.0`, `3.0`, `4.0`, `5.0` | Quarter of the game (5 is overtime). |
| `down` | double | Before snap | 16.0% | `1.0`, `2.0`, `3.0`, `4.0` | The down for the given play. |
| `goal_to_go` | double, int32 | Before snap | 0.0% | `0.0`, `1.0` | Binary indicator for whether or not the posteam is in a goal down situation. |
| `time` | string | Before snap | 0.0% | Structured value or free text (901 observed) | Time at start of play provided in string format as minutes:seconds remaining in the quarter. |
| `yrdln` | string | Before snap | 0.7% | Structured value or free text (1,569 observed) | String indicating the current field position for a given play. |
| `ydstogo` | double | Before snap | 0.0% | `0.0` to `43.0` | Numeric yards in distance from either the first down marker or the endzone in goal down situations. |
| `ydsnet` | double | After snap / retrospective | 1.1% | `-35.0` to `99.0` | Numeric value for total yards gained on the given drive. |
| `desc` | string | After snap / retrospective | 0.0% | Structured value or free text (249,859 observed) | Detailed string description for the given play. |
| `play_type` | string | Cohort label | 2.9% | `"extra_point"`, `"field_goal"`, `"kickoff"`, `"no_play"`, `"pass"`, `"punt"`, `"qb_kneel"`, `"qb_spike"`, `"run"` | String indicating the type of play: pass (includes sacks), run (includes scrambles), punt, field_goal, kickoff, extra_point, qb_kneel, qb_spike, no_play (timeouts and penalties), and missing for rows indicating end of play. |
| `yards_gained` | double | Target | 3.0% | `-34.0` to `98.0` | Numeric yards gained (or lost) by the possessing team, excluding yards gained via fumble recoveries and laterals. |
| `shotgun` | double | At snap | 0.0% | `0.0`, `1.0` | Binary indicator for whether or not the play was in shotgun formation. |
| `no_huddle` | double | At snap | 0.0% | `0.0`, `1.0` | Binary indicator for whether or not the play was in no_huddle formation. |
| `qb_dropback` | double | Cohort label | 2.9% | `0.0`, `1.0` | Binary indicator for whether or not the QB dropped back on the play (pass attempt, sack, or scrambled). |
| `qb_kneel` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator for whether or not the QB took a knee. |
| `qb_spike` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator for whether or not the QB spiked the ball. |
| `qb_scramble` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator for whether or not the QB scrambled. |
| `pass_length` | string | After snap / retrospective | 61.9% | `"deep"`, `"short"` | String indicator for pass length: short or deep. |
| `pass_location` | string | After snap / retrospective | 61.9% | `"left"`, `"middle"`, `"right"` | String indicator for pass location: left, middle, or right. |
| `air_yards` | double | After snap / retrospective | 61.7% | `-20.0` to `65.0` | Numeric value for distance in yards perpendicular to the line of scrimmage at where the targeted receiver either caught or didn't catch the ball. |
| `yards_after_catch` | double | After snap / retrospective | 75.3% | `-11.0` to `87.0` | Numeric value for distance in yards perpendicular to the yard line where the receiver made the reception to where the play ended. |
| `run_location` | string | After snap / retrospective | 70.2% | `"left"`, `"middle"`, `"right"` | String indicator for location of run: left, middle, or right. |
| `run_gap` | string | After snap / retrospective | 78.0% | `"end"`, `"guard"`, `"tackle"` | String indicator for line gap of run: end, guard, or tackle |
| `field_goal_result` | string | After snap / retrospective | 97.7% | `"blocked"`, `"made"`, `"missed"` | String indicator for result of field goal attempt: made, missed, or blocked. |
| `kick_distance` | double | After snap / retrospective | 84.8% | `-2.0` to `86.0` | Numeric distance in yards for kickoffs, field goals, and punts. |
| `extra_point_result` | string | After snap / retrospective | 97.4% | `"blocked"`, `"failed"`, `"good"` | String indicator for the result of the extra point attempt: good, failed, blocked, safety (touchback in defensive endzone is 1 point apparently), or aborted. |
| `two_point_conv_result` | string | After snap / retrospective | 99.7% | `"failure"`, `"success"` | String indicator for result of two point conversion attempt: success, failure, safety (touchback in defensive endzone is 1 point apparently), or return. |
| `home_timeouts_remaining` | double | Before snap | 0.0% | `0.0`, `1.0`, `2.0`, `3.0` | Numeric timeouts remaining in the half for the home team. |
| `away_timeouts_remaining` | double | Before snap | 0.0% | `-1.0`, `0.0`, `1.0`, `2.0`, `3.0` | Numeric timeouts remaining in the half for the away team. |
| `timeout` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for whether or not a timeout was called by either team. |
| `timeout_team` | string | After snap / retrospective | 95.6% | [NFL team codes](#nfl-team-codes) | String abbreviation for which team called the timeout. |
| `td_team` | string | After snap / retrospective | 97.1% | [NFL team codes](#nfl-team-codes) | String abbreviation for which team scored the touchdown. |
| `td_player_name` | string | After snap / retrospective | 97.1% | Identifier or entity label (1,025 observed) | String name of the player who scored a touchdown. |
| `td_player_id` | string | After snap / retrospective | 97.1% | Identifier or entity label (1,059 observed) | Unique identifier of the player who scored a touchdown. |
| `posteam_timeouts_remaining` | double | Before snap | 5.5% | `0.0`, `1.0`, `2.0`, `3.0` | Number of timeouts remaining for the possession team. |
| `defteam_timeouts_remaining` | double | Before snap | 5.5% | `-1.0`, `0.0`, `1.0`, `2.0`, `3.0` | Number of timeouts remaining for the team on defense. |
| `total_home_score` | double | Before snap | 0.0% | `0.0` to `70.0` | Score for the home team at the start of the play. |
| `total_away_score` | double | Before snap | 0.0% | `0.0` to `59.0` | Score for the away team at the start of the play. |
| `posteam_score` | double | Before snap | 5.5% | `0.0` to `70.0` | Score the posteam at the start of the play. |
| `defteam_score` | double | Before snap | 5.5% | `0.0` to `70.0` | Score the defteam at the start of the play. |
| `score_differential` | double | Before snap | 5.5% | `-56.0` to `55.0` | Score differential between the posteam and defteam at the start of the play. |
| `posteam_score_post` | double | After snap / retrospective | 5.5% | `0.0` to `70.0` | Score for the posteam at the end of the play. |
| `defteam_score_post` | double | After snap / retrospective | 5.5% | `0.0` to `70.0` | Score for the defteam at the end of the play. |
| `score_differential_post` | double | After snap / retrospective | 5.5% | `-56.0` to `56.0` | Score differential between the posteam and defteam at the end of the play. |
| `no_score_prob` | double | Verify timing or provenance | 0.0% | `0.0` to `1.0` | Predicted probability of no score occurring for the rest of the half based on the expected points model. |
| `opp_fg_prob` | double | Verify timing or provenance | 0.0% | `0.0` to `0.3822924792766571` | Predicted probability of the defteam scoring a FG next. 'Next' in this context means the next score in the same game half. |
| `opp_safety_prob` | double | Verify timing or provenance | 0.0% | `0.0` to `0.18729440867900848` | Predicted probability of the defteam scoring a safety next. 'Next' in this context means the next score in the same game half. |
| `opp_td_prob` | double | Verify timing or provenance | 0.0% | `0.0` to `0.4901638329029083` | Predicted probability of the defteam scoring a TD next. 'Next' in this context means the next score in the same game half. |
| `fg_prob` | double | Verify timing or provenance | 0.0% | `0.0` to `0.9976003901318506` | Predicted probability of the posteam scoring a FG next. 'Next' in this context means the next score in the same game half. |
| `safety_prob` | double | Verify timing or provenance | 0.0% | `0.0` to `0.06299137324094772` | Predicted probability of the posteam scoring a safety next. 'Next' in this context means the next score in the same game half. |
| `td_prob` | double | Verify timing or provenance | 0.0% | `0.0` to `0.9392269849777222` | Predicted probability of the posteam scoring a TD next. 'Next' in this context means the next score in the same game half. |
| `extra_point_prob` | double | Verify timing or provenance | 0.0% | `0.0` to `0.98824` | Predicted probability of the posteam scoring an extra point. |
| `two_point_conversion_prob` | double | Verify timing or provenance | 0.0% | `0.0` to `0.49` | Predicted probability of the posteam scoring the two point conversion. |
| `ep` | double | Verify timing or provenance | 1.2% | `-3.4208003021776676` to `6.593665642023552` | Using the scoring event probabilities, the estimated expected points with respect to the possession team for the given play. |
| `epa` | double | After snap / retrospective | 1.2% | `-13.03121838811785` to `8.882384350989014` | Expected points added (EPA) by the posteam for the given play. |
| `total_home_epa` | double | After snap / retrospective | 0.0% | `-53.45013982786156` to `62.79622200674331` | Cumulative total EPA for the home team in the game so far. |
| `total_away_epa` | double | After snap / retrospective | 0.0% | `-62.79622200674331` to `53.45013982786156` | Cumulative total EPA for the away team in the game so far. |
| `total_home_rush_epa` | double | After snap / retrospective | 0.0% | `-33.03118083507101` to `24.574805556592764` | Cumulative total rushing EPA for the home team in the game so far. |
| `total_away_rush_epa` | double | After snap / retrospective | 0.0% | `-24.574805556592764` to `33.03118083507101` | Cumulative total rushing EPA for the away team in the game so far. |
| `total_home_pass_epa` | double | After snap / retrospective | 0.0% | `-43.19351000672043` to `49.760437750053825` | Cumulative total passing EPA for the home team in the game so far. |
| `total_away_pass_epa` | double | After snap / retrospective | 0.0% | `-49.760437750053825` to `43.19351000672043` | Cumulative total passing EPA for the away team in the game so far. |
| `air_epa` | double | After snap / retrospective | 61.9% | `-8.912824667757377` to `7.454971208120696` | EPA from the air yards alone. For completions this represents the actual value provided through the air. For incompletions this represents the hypothetical value that could've been added through the air if the pass was completed. |
| `yac_epa` | double | After snap / retrospective | 61.9% | `-14.0` to `9.383382491301745` | EPA from the yards after catch alone. For completions this represents the actual value provided after the catch. For incompletions this represents the difference between the hypothetical air_epa and the play's raw observed EPA (how much the incomplete pass cost the posteam). |
| `comp_air_epa` | double | After snap / retrospective | 3.0% | `-8.912824667757377` to `6.814526117173955` | EPA from the air yards alone only for completions. |
| `comp_yac_epa` | double | After snap / retrospective | 3.0% | `-8.851686077425256` to `9.383382491301745` | EPA from the yards after catch alone only for completions. |
| `total_home_comp_air_epa` | double | After snap / retrospective | 0.0% | `-27.049821778272996` to `26.397958583693253` | Cumulative total completions air EPA for the home team in the game so far. |
| `total_away_comp_air_epa` | double | After snap / retrospective | 0.0% | `-26.397958583693253` to `27.049821778272996` | Cumulative total completions air EPA for the away team in the game so far. |
| `total_home_comp_yac_epa` | double | After snap / retrospective | 0.0% | `-33.75398547947407` to `35.91268990805838` | Cumulative total completions yac EPA for the home team in the game so far. |
| `total_away_comp_yac_epa` | double | After snap / retrospective | 0.0% | `-35.91268990805838` to `33.75398547947407` | Cumulative total completions yac EPA for the away team in the game so far. |
| `total_home_raw_air_epa` | double | After snap / retrospective | 0.0% | `-48.07477110193577` to `52.68555097978537` | Cumulative total raw air EPA for the home team in the game so far. |
| `total_away_raw_air_epa` | double | After snap / retrospective | 0.0% | `-52.68555097978537` to `48.07477110193577` | Cumulative total raw air EPA for the away team in the game so far. |
| `total_home_raw_yac_epa` | double | After snap / retrospective | 0.0% | `-59.82157609311957` to `65.50362093507962` | Cumulative total raw yac EPA for the home team in the game so far. |
| `total_away_raw_yac_epa` | double | After snap / retrospective | 0.0% | `-65.50362093507962` to `59.82157609311957` | Cumulative total raw yac EPA for the away team in the game so far. |
| `wp` | double | Verify timing or provenance | 0.6% | `3.0315910407807678e-05` to `0.9999717473983765` | Estimated win probabiity for the posteam given the current situation at the start of the given play. |
| `def_wp` | double | Verify timing or provenance | 0.6% | `2.8252601623535156e-05` to `0.9999696840895922` | Estimated win probability for the defteam. |
| `home_wp` | double | Verify timing or provenance | 0.0% | `0.0` to `1.0` | Estimated win probability for the home team. |
| `away_wp` | double | Verify timing or provenance | 0.0% | `0.0` to `1.0` | Estimated win probability for the away team. |
| `wpa` | double | After snap / retrospective | 1.5% | `-0.7521972982212901` to `0.8360617445141543` | Win probability added (WPA) for the posteam. |
| `vegas_wpa` | double | After snap / retrospective | 1.5% | `-0.93217` to `0.9449436436495084` | Win probability added (WPA) for the posteam: spread_adjusted model. |
| `vegas_home_wpa` | double | After snap / retrospective | 0.6% | `-0.7900393408490345` to `0.9449436436495084` | Win probability added (WPA) for the home team: spread_adjusted model. |
| `home_wp_post` | double | After snap / retrospective | 7.0% | `0.0` to `1.0` | Estimated win probability for the home team at the end of the play. |
| `away_wp_post` | double | After snap / retrospective | 7.0% | `0.0` to `1.0` | Estimated win probability for the away team at the end of the play. |
| `vegas_wp` | double | Verify timing or provenance | 0.6% | `8.166945924469636e-07` to `1.0` | Estimated win probabiity for the posteam given the current situation at the start of the given play, incorporating pre-game Vegas line. |
| `vegas_home_wp` | double | Verify timing or provenance | 0.0% | `0.0` to `1.0` | Estimated win probability for the home team incorporating pre-game Vegas line. |
| `total_home_rush_wpa` | double | After snap / retrospective | 0.0% | `-1.0709741192250677` to `0.9734873713358635` | Cumulative total rushing WPA for the home team in the game so far. |
| `total_away_rush_wpa` | double | After snap / retrospective | 0.0% | `-0.9734873713358635` to `1.0709741192250677` | Cumulative total rushing WPA for the away team in the game so far. |
| `total_home_pass_wpa` | double | After snap / retrospective | 0.0% | `-1.579743228108493` to `1.031249177667275` | Cumulative total passing WPA for the home team in the game so far. |
| `total_away_pass_wpa` | double | After snap / retrospective | 0.0% | `-1.031249177667275` to `1.579743228108493` | Cumulative total passing WPA for the away team in the game so far. |
| `air_wpa` | double | After snap / retrospective | 61.9% | `-0.9897599816322327` to `0.9699407003718079` | WPA through the air (same logic as air_epa). |
| `yac_wpa` | double | After snap / retrospective | 61.9% | `-1.0` to `1.0` | WPA from yards after the catch (same logic as yac_epa). |
| `comp_air_wpa` | double | After snap / retrospective | 3.0% | `-0.9457181692123413` to `0.9699407003718079` | The air_wpa for completions only. |
| `comp_yac_wpa` | double | After snap / retrospective | 3.0% | `-0.9699538331478834` to `0.9246185421943665` | The yac_wpa for completions only. |
| `total_home_comp_air_wpa` | double | After snap / retrospective | 0.0% | `-1.7048336055383553` to `3.0175069247978037` | Cumulative total completions air WPA for the home team in the game so far. |
| `total_away_comp_air_wpa` | double | After snap / retrospective | 0.0% | `-3.0175069247978037` to `1.7048336055383553` | Cumulative total completions air WPA for the away team in the game so far. |
| `total_home_comp_yac_wpa` | double | After snap / retrospective | 0.0% | `-2.443049136300712` to `1.8799446505140787` | Cumulative total completions yac WPA for the home team in the game so far. |
| `total_away_comp_yac_wpa` | double | After snap / retrospective | 0.0% | `-1.8799446505140787` to `2.443049136300712` | Cumulative total completions yac WPA for the away team in the game so far. |
| `total_home_raw_air_wpa` | double | After snap / retrospective | 0.0% | `-3.0312687436817214` to `3.905425994589482` | Cumulative total raw air WPA for the home team in the game so far. |
| `total_away_raw_air_wpa` | double | After snap / retrospective | 0.0% | `-3.905425994589482` to `3.0312687436817214` | Cumulative total raw air WPA for the away team in the game so far. |
| `total_home_raw_yac_wpa` | double | After snap / retrospective | 0.0% | `-4.028087676830764` to `3.5685527054755` | Cumulative total raw yac WPA for the home team in the game so far. |
| `total_away_raw_yac_wpa` | double | After snap / retrospective | 0.0% | `-3.5685527054755` to `4.028087676830764` | Cumulative total raw yac WPA for the away team in the game so far. |
| `punt_blocked` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the punt was blocked. |
| `first_down_rush` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if a running play converted the first down. |
| `first_down_pass` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if a passing play converted the first down. |
| `first_down_penalty` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if a penalty converted the first down. |
| `third_down_converted` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the first down was converted on third down. |
| `third_down_failed` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the posteam failed to convert first down on third down. |
| `fourth_down_converted` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the first down was converted on fourth down. |
| `fourth_down_failed` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the posteam failed to convert first down on fourth down. |
| `incomplete_pass` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the pass was incomplete. |
| `touchback` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator for if a touchback occurred on the play. |
| `interception` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the pass was intercepted. |
| `punt_inside_twenty` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the punt ended inside the twenty yard line. |
| `punt_in_endzone` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the punt was in the endzone. |
| `punt_out_of_bounds` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the punt went out of bounds. |
| `punt_downed` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the punt was downed. |
| `punt_fair_catch` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the punt was caught with a fair catch. |
| `kickoff_inside_twenty` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the kickoff ended inside the twenty yard line. |
| `kickoff_in_endzone` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the kickoff was in the endzone. |
| `kickoff_out_of_bounds` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the kickoff went out of bounds. |
| `kickoff_downed` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the kickoff was downed. |
| `kickoff_fair_catch` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the kickoff was caught with a fair catch. |
| `fumble_forced` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the fumble was forced. |
| `fumble_not_forced` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the fumble was not forced. |
| `fumble_out_of_bounds` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the fumble went out of bounds. |
| `solo_tackle` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator if the play had a solo tackle (could be multiple due to fumbles). |
| `safety` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for whether or not a safety occurred. |
| `penalty` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for whether or not a penalty occurred. |
| `tackled_for_loss` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for whether or not a tackle for loss on a run play occurred. |
| `fumble_lost` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the fumble was lost. |
| `own_kickoff_recovery` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the kicking team recovered the kickoff. |
| `own_kickoff_recovery_td` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the kicking team recovered the kickoff and scored a TD. |
| `qb_hit` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator if the QB was hit on the play. |
| `rush_attempt` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the play was a run. |
| `pass_attempt` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the play was a pass attempt (includes sacks). |
| `sack` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the play ended in a sack. |
| `touchdown` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the play resulted in a TD. |
| `pass_touchdown` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the play resulted in a passing TD. |
| `rush_touchdown` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the play resulted in a rushing TD. |
| `return_touchdown` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the play resulted in a return TD. Returns may occur on any of: interception, fumble, kickoff, punt, or blocked kicks. |
| `extra_point_attempt` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for extra point attempt. |
| `two_point_attempt` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for two point conversion attempt. |
| `field_goal_attempt` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for field goal attempt. |
| `kickoff_attempt` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for kickoff. |
| `punt_attempt` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for punts. |
| `fumble` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if a fumble occurred. |
| `complete_pass` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if the pass was completed. |
| `assist_tackle` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if an assist tackle occurred. |
| `lateral_reception` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if a lateral occurred on the reception. |
| `lateral_rush` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if a lateral occurred on a run. |
| `lateral_return` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if a lateral occurred on a return. Returns may occur on any of: interception, fumble, kickoff, punt, or blocked kicks. |
| `lateral_recovery` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if a lateral occurred on a fumble recovery. |
| `passer_player_id` | string | After snap / retrospective | 58.7% | Identifier or entity label (278 observed) | Unique identifier for the player that attempted the pass. |
| `passer_player_name` | string | After snap / retrospective | 58.7% | Identifier or entity label (278 observed) | String name for the player that attempted the pass. |
| `passing_yards` | double | After snap / retrospective | 75.3% | `-24.0` to `98.0` | Numeric yards by the passer_player_name, including yards gained in pass plays with laterals. This should equal official passing statistics. |
| `receiver_player_id` | string | After snap / retrospective | 63.2% | Identifier or entity label (1,111 observed) | Unique identifier for the receiver that was targeted on the pass. |
| `receiver_player_name` | string | After snap / retrospective | 63.2% | Identifier or entity label (1,059 observed) | String name for the targeted receiver. |
| `receiving_yards` | double | After snap / retrospective | 75.3% | `-13.0` to `98.0` | Numeric yards by the receiver_player_name, excluding yards gained in pass plays with laterals. This should equal official receiving statistics but could miss yards gained in pass plays with laterals. Please see the description of `lateral_receiver_player_name` for further information. |
| `rusher_player_id` | string | After snap / retrospective | 69.0% | Identifier or entity label (810 observed) | Unique identifier for the player that attempted the run. |
| `rusher_player_name` | string | After snap / retrospective | 69.0% | Identifier or entity label (784 observed) | String name for the player that attempted the run. |
| `rushing_yards` | double | After snap / retrospective | 69.0% | `-34.0` to `93.0` | Numeric yards by the rusher_player_name, excluding yards gained in rush plays with laterals. This should equal official rushing statistics but could miss yards gained in rush plays with laterals. Please see the description of `lateral_rusher_player_name` for further information. |
| `lateral_receiver_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (72 observed) | Unique identifier for the player that received the last(!) lateral on a pass play. |
| `lateral_receiver_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (73 observed) | String name for the player that received the last(!) lateral on a pass play. If there were multiple laterals in the same play, this will only be the last player who received a lateral. Please see &lt;https://github.com/mrcaseb/nfl-data/tree/master/data/lateral_yards&gt; for a list of plays where multiple players recorded lateral receiving yards. |
| `lateral_receiving_yards` | double | After snap / retrospective | 100.0% | `-23.0` to `80.0` | Numeric yards by the `lateral_receiver_player_name` in pass plays with laterals. Please see the description of `lateral_receiver_player_name` for further information. |
| `lateral_rusher_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (14 observed) | Unique identifier for the player that received the last(!) lateral on a run play. |
| `lateral_rusher_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (14 observed) | String name for the player that received the last(!) lateral on a run play. If there were multiple laterals in the same play, this will only be the last player who received a lateral. Please see &lt;https://github.com/mrcaseb/nfl-data/tree/master/data/lateral_yards&gt; for a list of plays where multiple players recorded lateral rushing yards. |
| `lateral_rushing_yards` | double | After snap / retrospective | 100.0% | `-20.0` to `15.0` | Numeric yards by the `lateral_rusher_player_name` in run plays with laterals. Please see the description of `lateral_rusher_player_name` for further information. |
| `lateral_sack_player_id` | string | After snap / retrospective | 100.0% | All missing | Unique identifier for the player that received the lateral on a sack. |
| `lateral_sack_player_name` | string | After snap / retrospective | 100.0% | All missing | String name for the player that received the lateral on a sack. |
| `interception_player_id` | string | After snap / retrospective | 99.1% | Identifier or entity label (663 observed) | Unique identifier for the player that intercepted the pass. |
| `interception_player_name` | string | After snap / retrospective | 99.1% | Identifier or entity label (650 observed) | String name for the player that intercepted the pass. |
| `lateral_interception_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (7 observed) | Unique indentifier for the player that received the lateral on an interception. |
| `lateral_interception_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (7 observed) | String name for the player that received the lateral on an interception. |
| `punt_returner_player_id` | string | After snap / retrospective | 96.9% | Identifier or entity label (266 observed) | Unique identifier for the punt returner. |
| `punt_returner_player_name` | string | After snap / retrospective | 96.9% | Identifier or entity label (265 observed) | String name for the punt returner. |
| `lateral_punt_returner_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (2 observed) | Unique identifier for the player that received the lateral on a punt return. |
| `lateral_punt_returner_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (2 observed) | String name for the player that received the lateral on a punt return. |
| `kickoff_returner_player_name` | string | After snap / retrospective | 97.3% | Identifier or entity label (457 observed) | String name for the kickoff returner. |
| `kickoff_returner_player_id` | string | After snap / retrospective | 97.3% | Identifier or entity label (472 observed) | Unique identifier for the kickoff returner. |
| `lateral_kickoff_returner_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (11 observed) | Unique identifier for the player that received the lateral on a kickoff return. |
| `lateral_kickoff_returner_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (11 observed) | String name for the player that received the lateral on a kickoff return. |
| `punter_player_id` | string | After snap / retrospective | 95.6% | Identifier or entity label (78 observed) | Unique identifier for the punter. |
| `punter_player_name` | string | After snap / retrospective | 95.6% | Identifier or entity label (78 observed) | String name for the punter. |
| `kicker_player_name` | string | After snap / retrospective | 89.3% | Identifier or entity label (131 observed) | String name for the kicker on FG or kickoff. |
| `kicker_player_id` | string | After snap / retrospective | 89.3% | Identifier or entity label (131 observed) | Unique identifier for the kicker on FG or kickoff. |
| `own_kickoff_recovery_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (25 observed) | Unique identifier for the player that recovered their own kickoff. |
| `own_kickoff_recovery_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (25 observed) | String name for the player that recovered their own kickoff. |
| `blocked_player_id` | string | After snap / retrospective | 99.9% | Identifier or entity label (156 observed) | Unique identifier for the player that blocked the punt or FG. |
| `blocked_player_name` | string | After snap / retrospective | 99.9% | Identifier or entity label (153 observed) | String name for the player that blocked the punt or FG. |
| `tackle_for_loss_1_player_id` | string | After snap / retrospective | 94.6% | Identifier or entity label (1,355 observed) | Unique identifier for one of the potential players with the tackle for loss. |
| `tackle_for_loss_1_player_name` | string | After snap / retrospective | 94.6% | Identifier or entity label (1,275 observed) | String name for one of the potential players with the tackle for loss. |
| `tackle_for_loss_2_player_id` | string | After snap / retrospective | 100.0% | All missing | Unique identifier for one of the potential players with the tackle for loss. |
| `tackle_for_loss_2_player_name` | string | After snap / retrospective | 100.0% | All missing | String name for one of the potential players with the tackle for loss. |
| `qb_hit_1_player_id` | string | After snap / retrospective | 93.8% | Identifier or entity label (1,203 observed) | Unique identifier for one of the potential players that hit the QB. No sack as the QB was not the ball carrier. For sacks please see `sack_player` or `half_sack_*_player`. |
| `qb_hit_1_player_name` | string | After snap / retrospective | 93.8% | Identifier or entity label (1,149 observed) | String name for one of the potential players that hit the QB. No sack as the QB was not the ball carrier. For sacks please see `sack_player` or `half_sack_*_player`. |
| `qb_hit_2_player_id` | string | After snap / retrospective | 99.7% | Identifier or entity label (404 observed) | Unique identifier for one of the potential players that hit the QB. No sack as the QB was not the ball carrier. For sacks please see `sack_player` or `half_sack_*_player`. |
| `qb_hit_2_player_name` | string | After snap / retrospective | 99.7% | Identifier or entity label (397 observed) | String name for one of the potential players that hit the QB. No sack as the QB was not the ball carrier. For sacks please see `sack_player` or `half_sack_*_player`. |
| `forced_fumble_player_1_team` | string | After snap / retrospective | 99.1% | [NFL team codes](#nfl-team-codes) | Team of one of the players with a forced fumble. |
| `forced_fumble_player_1_player_id` | string | After snap / retrospective | 99.1% | Identifier or entity label (954 observed) | Unique identifier of one of the players with a forced fumble. |
| `forced_fumble_player_1_player_name` | string | After snap / retrospective | 99.1% | Identifier or entity label (905 observed) | String name of one of the players with a forced fumble. |
| `forced_fumble_player_2_team` | string | After snap / retrospective | 100.0% | `"ATL"`, `"BUF"`, `"CHI"`, `"CIN"`, `"DAL"`, `"DET"`, `"HOU"`, `"IND"`, `"LA"`, `"LAC"`, `"NO"`, `"NYG"`, `"NYJ"`, `"PIT"`, `"SEA"`, `"SF"`, `"WAS"` | Team of one of the players with a forced fumble. |
| `forced_fumble_player_2_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (23 observed) | Unique identifier of one of the players with a forced fumble. |
| `forced_fumble_player_2_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (23 observed) | String name of one of the players with a forced fumble. |
| `solo_tackle_1_team` | string | After snap / retrospective | 58.4% | [NFL team codes](#nfl-team-codes) | Team of one of the players with a solo tackle. |
| `solo_tackle_2_team` | string | After snap / retrospective | 99.9% | [NFL team codes](#nfl-team-codes) | Team of one of the players with a solo tackle. |
| `solo_tackle_1_player_id` | string | After snap / retrospective | 58.4% | Identifier or entity label (3,036 observed) | Unique identifier of one of the players with a solo tackle. |
| `solo_tackle_2_player_id` | string | After snap / retrospective | 99.9% | Identifier or entity label (309 observed) | Unique identifier of one of the players with a solo tackle. |
| `solo_tackle_1_player_name` | string | After snap / retrospective | 58.4% | Identifier or entity label (2,737 observed) | String name of one of the players with a solo tackle. |
| `solo_tackle_2_player_name` | string | After snap / retrospective | 99.9% | Identifier or entity label (304 observed) | String name of one of the players with a solo tackle. |
| `assist_tackle_1_player_id` | string | After snap / retrospective | 82.5% | Identifier or entity label (2,292 observed) | Unique identifier of one of the players with a tackle assist. |
| `assist_tackle_1_player_name` | string | After snap / retrospective | 82.5% | Identifier or entity label (2,102 observed) | String name of one of the players with a tackle assist. |
| `assist_tackle_1_team` | string | After snap / retrospective | 82.5% | [NFL team codes](#nfl-team-codes) | Team of one of the players with a tackle assist. |
| `assist_tackle_2_player_id` | string | After snap / retrospective | 87.6% | Identifier or entity label (2,193 observed) | Unique identifier of one of the players with a tackle assist. |
| `assist_tackle_2_player_name` | string | After snap / retrospective | 87.6% | Identifier or entity label (2,009 observed) | String name of one of the players with a tackle assist. |
| `assist_tackle_2_team` | string | After snap / retrospective | 87.6% | [NFL team codes](#nfl-team-codes) | Team of one of the players with a tackle assist. |
| `assist_tackle_3_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (5 observed) | Unique identifier of one of the players with a tackle assist. |
| `assist_tackle_3_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (5 observed) | String name of one of the players with a tackle assist. |
| `assist_tackle_3_team` | string | After snap / retrospective | 100.0% | `"MIA"`, `"SEA"`, `"TEN"`, `"WAS"` | Team of one of the players with a tackle assist. |
| `assist_tackle_4_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (5 observed) | Unique identifier of one of the players with a tackle assist. |
| `assist_tackle_4_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (5 observed) | String name of one of the players with a tackle assist. |
| `assist_tackle_4_team` | string | After snap / retrospective | 100.0% | `"MIA"`, `"SEA"`, `"TEN"`, `"WAS"` | Team of one of the players with a tackle assist. |
| `tackle_with_assist` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator for if there has been a tackle with assist. |
| `tackle_with_assist_1_player_id` | string | After snap / retrospective | 94.9% | Identifier or entity label (1,535 observed) | Unique identifier of one of the players with a tackle with assist. |
| `tackle_with_assist_1_player_name` | string | After snap / retrospective | 94.9% | Identifier or entity label (1,437 observed) | String name of one of the players with a tackle with assist. |
| `tackle_with_assist_1_team` | string | After snap / retrospective | 94.9% | [NFL team codes](#nfl-team-codes) | Team of one of the players with a tackle with assist. |
| `tackle_with_assist_2_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (1 observed) | Unique identifier of one of the players with a tackle with assist. |
| `tackle_with_assist_2_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (1 observed) | String name of one of the players with a tackle with assist. |
| `tackle_with_assist_2_team` | string | After snap / retrospective | 100.0% | `"ATL"` | Team of one of the players with a tackle with assist. |
| `pass_defense_1_player_id` | string | After snap / retrospective | 95.2% | Identifier or entity label (1,283 observed) | Unique identifier of one of the players with a pass defense. |
| `pass_defense_1_player_name` | string | After snap / retrospective | 95.2% | Identifier or entity label (1,212 observed) | String name of one of the players with a pass defense. |
| `pass_defense_2_player_id` | string | After snap / retrospective | 99.8% | Identifier or entity label (353 observed) | Unique identifier of one of the players with a pass defense. |
| `pass_defense_2_player_name` | string | After snap / retrospective | 99.8% | Identifier or entity label (346 observed) | String name of one of the players with a pass defense. |
| `fumbled_1_team` | string | After snap / retrospective | 98.7% | [NFL team codes](#nfl-team-codes) | Team of one of the first player with a fumble. |
| `fumbled_1_player_id` | string | After snap / retrospective | 98.7% | Identifier or entity label (813 observed) | Unique identifier of the first player who fumbled on the play. |
| `fumbled_1_player_name` | string | After snap / retrospective | 98.7% | Identifier or entity label (787 observed) | String name of one of the first player who fumbled on the play. |
| `fumbled_2_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (40 observed) | Unique identifier of the second player who fumbled on the play. |
| `fumbled_2_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (40 observed) | String name of one of the second player who fumbled on the play. |
| `fumbled_2_team` | string | After snap / retrospective | 100.0% | `"ATL"`, `"BAL"`, `"CAR"`, `"CHI"`, `"CIN"`, `"CLE"`, `"DAL"`, `"DET"`, `"GB"`, `"HOU"`, `"IND"`, `"JAX"`, `"KC"`, `"LA"`, `"LAC"`, `"MIA"`, `"MIN"`, `"NO"`, `"NYG"`, `"PHI"`, `"PIT"`, `"SEA"`, `"TB"`, `"TEN"`, `"WAS"` | Team of one of the second player with a fumble. |
| `fumble_recovery_1_team` | string | After snap / retrospective | 98.8% | [NFL team codes](#nfl-team-codes) | Team of one of the players with a fumble recovery. |
| `fumble_recovery_1_yards` | double | After snap / retrospective | 98.8% | `-9.0` to `102.0` | Yards gained by one of the players with a fumble recovery. |
| `fumble_recovery_1_player_id` | string | After snap / retrospective | 98.8% | Identifier or entity label (1,501 observed) | Unique identifier of one of the players with a fumble recovery. |
| `fumble_recovery_1_player_name` | string | After snap / retrospective | 98.8% | Identifier or entity label (1,408 observed) | String name of one of the players with a fumble recovery. |
| `fumble_recovery_2_team` | string | After snap / retrospective | 100.0% | `"ATL"`, `"BUF"`, `"CAR"`, `"CHI"`, `"CIN"`, `"DAL"`, `"GB"`, `"HOU"`, `"IND"`, `"JAX"`, `"LA"`, `"LAC"`, `"MIA"`, `"MIN"`, `"NO"`, `"NYG"`, `"NYJ"`, `"PIT"`, `"SEA"`, `"TB"`, `"TEN"`, `"WAS"` | Team of one of the players with a fumble recovery. |
| `fumble_recovery_2_yards` | double | After snap / retrospective | 100.0% | `-6.0` to `28.0` | Yards gained by one of the players with a fumble recovery. |
| `fumble_recovery_2_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (35 observed) | Unique identifier of one of the players with a fumble recovery. |
| `fumble_recovery_2_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (35 observed) | String name of one of the players with a fumble recovery. |
| `sack_player_id` | string | After snap / retrospective | 97.6% | Identifier or entity label (944 observed) | Unique identifier of the player who recorded a solo sack. |
| `sack_player_name` | string | After snap / retrospective | 97.6% | Identifier or entity label (910 observed) | String name of the player who recorded a solo sack. |
| `half_sack_1_player_id` | string | After snap / retrospective | 99.7% | Identifier or entity label (429 observed) | Unique identifier of the first player who recorded half a sack. |
| `half_sack_1_player_name` | string | After snap / retrospective | 99.7% | Identifier or entity label (419 observed) | String name of the first player who recorded half a sack. |
| `half_sack_2_player_id` | string | After snap / retrospective | 99.7% | Identifier or entity label (419 observed) | Unique identifier of the second player who recorded half a sack. |
| `half_sack_2_player_name` | string | After snap / retrospective | 99.7% | Identifier or entity label (412 observed) | String name of the second player who recorded half a sack. |
| `return_team` | string | After snap / retrospective | 89.0% | [NFL team codes](#nfl-team-codes) | String abbreviation of the return team. Returns may occur on any of: interception, fumble, kickoff, punt, or blocked kicks. |
| `return_yards` | double | After snap / retrospective | 3.0% | `-17.0` to `105.0` | Yards gained by the return team. Returns may occur on any of: interception, fumble, kickoff, punt, or blocked kicks. |
| `penalty_team` | string | After snap / retrospective | 93.0% | [NFL team codes](#nfl-team-codes) | String abbreviation of the team with the penalty. |
| `penalty_player_id` | string | After snap / retrospective | 93.6% | Identifier or entity label (2,910 observed) | Unique identifier for the player with the penalty. |
| `penalty_player_name` | string | After snap / retrospective | 93.6% | Identifier or entity label (2,644 observed) | String name for the player with the penalty. |
| `penalty_yards` | double | After snap / retrospective | 93.0% | `0.0` to `52.0` | Yards gained (or lost) by the posteam from the penalty. |
| `replay_or_challenge` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator for whether or not a replay or challenge. |
| `replay_or_challenge_result` | string | After snap / retrospective | 99.3% | `"reversed"`, `"upheld"` | String indicating the result of the replay or challenge. |
| `penalty_type` | string | After snap / retrospective | 93.0% | `"Chop Block"`, `"Clipping"`, `"Defensive Delay of Game"`, `"Defensive Holding"`, `"Defensive Offside"`, `"Defensive Pass Interference"`, `"Defensive Too Many Men on Field"`, `"Delay of Game"`, `"Delay of Kickoff"`, `"Disqualification"`, `"Encroachment"`, `"Face Mask"`, `"Fair Catch Interference"`, `"False Start"`, `"Hip Drop Tackle"`, `"Horse Collar Tackle"`, `"Illegal Bat"`, `"Illegal Blindside Block"`, `"Illegal Block Above the Waist"`, `"Illegal Contact"`, `"Illegal Crackback"`, `"Illegal Double-Team Block"`, `"Illegal Formation"`, `"Illegal Forward Handoff"`, `"Illegal Forward Pass"`, `"Illegal Kick/Kicking Loose Ball"`, `"Illegal Motion"`, `"Illegal Peelback"`, `"Illegal Shift"`, `"Illegal Substitution"`, `"Illegal Touch Kick"`, `"Illegal Touch Pass"`, `"Illegal Use of Hands"`, `"Ineligible Downfield Kick"`, `"Ineligible Downfield Pass"`, `"Intentional Grounding"`, `"Invalid Fair Catch Signal"`, `"Kick Catch Interference"`, `"Kickoff Out of Bounds"`, `"Kickoff Short of Landing Zone"`, `"Leaping"`, `"Leverage"`, `"Low Block"`, `"Lowering the Head to Initiate Contact"`, `"Lowering the Head to Make Forcible Contact"`, `"Neutral Zone Infraction"`, `"Offensive Holding"`, `"Offensive Offside"`, `"Offensive Pass Interference"`, `"Offensive Too Many Men on Field"`, `"Offside on Free Kick"`, `"Player Out of Bounds on Kick"`, `"Roughing the Kicker"`, `"Roughing the Passer"`, `"Running Into the Kicker"`, `"Taunting"`, `"Tripping"`, `"Unnecessary Roughness"`, `"Unsportsmanlike Conduct"` | String indicating the penalty type of the first penalty in the given play. Will be `NA` if `desc` is missing the type. |
| `defensive_two_point_attempt` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator whether or not the defense was able to have an attempt on a two point conversion, this results following a turnover. |
| `defensive_two_point_conv` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator whether or not the defense successfully scored on the two point conversion. |
| `defensive_extra_point_attempt` | double | After snap / retrospective | 3.0% | `0.0` | Binary indicator whether or not the defense was able to have an attempt on an extra point attempt, this results following a blocked attempt that the defense recovers the ball. |
| `defensive_extra_point_conv` | double | After snap / retrospective | 3.0% | `0.0` | Binary indicator whether or not the defense successfully scored on an extra point attempt. |
| `safety_player_name` | string | After snap / retrospective | 100.0% | Identifier or entity label (42 observed) | String name for the player who scored a safety. |
| `safety_player_id` | string | After snap / retrospective | 100.0% | Identifier or entity label (42 observed) | Unique identifier for the player who scored a safety. |
| `season` | int32 | Before snap | 0.0% | `2021` to `2026` | 4 digit number indicating to which season the game belongs to. |
| `cp` | double | After snap / retrospective | 63.4% | `0.14938786625862122` to `0.9259499907493591` | Numeric value indicating the probability for a complete pass based on comparable game situations. |
| `cpoe` | double | After snap / retrospective | 63.4% | `-92.34400391578674` to `82.88589715957642` | For a single pass play this is 1 - cp when the pass was completed or 0 - cp when the pass was incomplete. Analyzed for a whole game or season an indicator for the passer how much over or under expectation his completion percentage was. |
| `series` | double | Key / grouping | 0.0% | Identifier or entity label (80 observed) | Starts at 1, each new first down increments, numbers shared across both teams NA: kickoffs, extra point/two point conversion attempts, non-plays, no posteam |
| `series_success` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | 1: scored touchdown, gained enough yards for first down. |
| `series_result` | string | After snap / retrospective | 0.0% | `"End of half"`, `"Field goal"`, `"First down"`, `"Missed field goal"`, `"Opp touchdown"`, `"Punt"`, `"QB kneel"`, `"Safety"`, `"Touchdown"`, `"Turnover"`, `"Turnover on downs"` | Possible values: First down, Touchdown, Opp touchdown, Field goal, Missed field goal, Safety, Turnover, Punt, Turnover on downs, QB kneel, End of half |
| `order_sequence` | double | Key / grouping | 0.0% | Identifier or entity label (5,156 observed) | Column provided by NFL to fix out-of-order plays. Available 2011 and beyond with source "nfl". |
| `start_time` | string | Verify timing or provenance | 0.0% | Structured value or free text (1,506 observed) | Kickoff time in eastern time zone. |
| `time_of_day` | string | Verify timing or provenance | 3.0% | Structured value or free text (263,810 observed) | Time of day of play in UTC "HH:MM:SS" format. Available 2011 and beyond with source "nfl". |
| `stadium` | string | Before snap | 0.0% | `"AT&T Stadium"`, `"Acrisure Stadium"`, `"Allegiant Stadium"`, `"Allianz Arena"`, `"Arena Corinthians"`, `"Arrowhead Stadium"`, `"Bank of America Stadium"`, `"Bernabeu"`, `"Caesars Superdome"`, `"Cleveland Browns Stadium"`, `"Commanders Field"`, `"Croke Park"`, `"Empower Field at Mile High"`, `"Estadio Azteca (Mexico City)"`, `"EverBank Stadium"`, `"FC Bayern Munich Stadium"`, `"Ford Field"`, `"Frankfurt Stadium"`, `"GEHA Field at Arrowhead Stadium"`, `"Gillette Stadium"`, `"Hard Rock Stadium"`, `"Highmark Stadium"`, `"Huntington Bank Field"`, `"Lambeau Field"`, `"Levi's® Stadium"`, `"Lincoln Financial Field"`, `"Lucas Oil Stadium"`, `"Lumen Field"`, `"M&T Bank Stadium"`, `"Maracana Stadium"`, `"Melbourne Cricket Ground"`, `"Mercedes-Benz Stadium"`, `"MetLife Stadium"`, `"NRG Stadium"`, `"Nissan Stadium"`, `"Northwest Stadium"`, `"Olympic Stadium"`, `"Paycor Stadium"`, `"Raymond James Stadium"`, `"Reliant Stadium"`, `"SoFi Stadium"`, `"Soldier Field"`, `"Stade de France"`, `"State Farm Stadium"`, `"Tottenham Hotspur Stadium"`, `"U.S. Bank Stadium"`, `"Wembley Stadium"` | Game site name. |
| `weather` | string | Verify timing or provenance | 5.0% | Structured value or free text (1,448 observed) | String describing the weather including temperature, humidity and wind (direction and speed). Doesn't change during the game! |
| `nfl_api_id` | string | Key / grouping | 0.0% | Identifier or entity label (1,575 observed) | UUID of the game in the new NFL API. |
| `play_clock` | string | Verify timing or provenance | 0.0% | Structured value or free text (1 observed) | Time on the playclock when the ball was snapped. |
| `play_deleted` | double | After snap / retrospective | 0.0% | `0.0` | Binary indicator for deleted plays. |
| `play_type_nfl` | string | After snap / retrospective | 0.0% | `"COMMENT"`, `"END_GAME"`, `"END_QUARTER"`, `"FIELD_GOAL"`, `"FREE_KICK"`, `"FUMBLE_RECOVERED_BY_OPPONENT"`, `"GAME_START"`, `"INTERCEPTION"`, `"KICK_OFF"`, `"PASS"`, `"PAT2"`, `"PENALTY"`, `"PUNT"`, `"RUSH"`, `"SACK"`, `"TIMEOUT"`, `"UNSPECIFIED"`, `"XP_KICK"` | Play type as listed in the NFL source. Slightly different to the regular play_type variable. |
| `special_teams_play` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator for whether play is special teams play from NFL source. Available 2011 and beyond with source "nfl". |
| `st_play_type` | string | After snap / retrospective | 100.0% | All missing | Type of special teams play from NFL source. Available 2011 and beyond with source "nfl". |
| `end_clock_time` | string | After snap / retrospective | 33.2% | Structured value or free text (182,762 observed) | Game time at the end of a given play. |
| `end_yard_line` | string | After snap / retrospective | 100.0% | All missing | String indicating the yardline at the end of the given play consisting of team half and yard line number. |
| `fixed_drive` | double | Key / grouping | 0.0% | Identifier or entity label (35 observed) | Manually created drive number in a game. |
| `fixed_drive_result` | string | After snap / retrospective | 0.0% | `"End of half"`, `"Field goal"`, `"Missed field goal"`, `"Opp touchdown"`, `"Punt"`, `"Safety"`, `"Touchdown"`, `"Turnover"`, `"Turnover on downs"` | Manually created drive result. |
| `drive_real_start_time` | string | Verify timing or provenance | 1.1% | Structured value or free text (34,182 observed) | Local day time when the drive started (currently not used by the NFL and therefore mostly 'NA'). |
| `drive_play_count` | double | After snap / retrospective | 1.1% | `0.0` to `21.0` | Numeric value of how many regular plays happened in a given drive. |
| `drive_time_of_possession` | string | After snap / retrospective | 1.1% | Structured value or free text (625 observed) | Time of possession in a given drive. |
| `drive_first_downs` | double | After snap / retrospective | 1.1% | `0.0` to `9.0` | Number of first downs in a given drive. |
| `drive_inside20` | double | After snap / retrospective | 1.1% | `0.0`, `1.0` | Binary indicator if the offense was able to get inside the opponents 20 yard line. |
| `drive_ended_with_score` | double | After snap / retrospective | 1.1% | `0.0`, `1.0` | Binary indicator the drive ended with a score. |
| `drive_quarter_start` | double | Verify timing or provenance | 1.1% | `1.0`, `2.0`, `3.0`, `4.0`, `5.0` | Numeric value indicating in which quarter the given drive has started. |
| `drive_quarter_end` | double | After snap / retrospective | 1.1% | `1.0`, `2.0`, `3.0`, `4.0`, `5.0` | Numeric value indicating in which quarter the given drive has ended. |
| `drive_yards_penalized` | double | After snap / retrospective | 1.1% | `-50.0` to `67.0` | Numeric value of how many yards the offense gained or lost through penalties in the given drive. |
| `drive_start_transition` | string | Verify timing or provenance | 1.1% | `"BLOCKED_FG"`, `"BLOCKED_FG,_DOWNS"`, `"BLOCKED_PUNT"`, `"BLOCKED_PUNT,_DOWNS"`, `"DOWNS"`, `"FUMBLE"`, `"INTERCEPTION"`, `"KICKOFF"`, `"MISSED_FG"`, `"MUFFED_FG"`, `"MUFFED_KICKOFF"`, `"MUFFED_PUNT"`, `"ONSIDE_KICK"`, `"OWN_KICKOFF"`, `"PUNT"` | String indicating how the offense got the ball. |
| `drive_end_transition` | string | After snap / retrospective | 1.1% | `"BLOCKED_FG"`, `"BLOCKED_FG,_DOWNS"`, `"BLOCKED_PUNT"`, `"BLOCKED_PUNT,_DOWNS"`, `"DOWNS"`, `"END_GAME"`, `"END_HALF"`, `"FIELD_GOAL"`, `"FUMBLE"`, `"FUMBLE,_SAFETY"`, `"INTERCEPTION"`, `"MISSED_FG"`, `"PUNT"`, `"SAFETY"`, `"TOUCHDOWN"` | String indicating how the offense lost the ball. |
| `drive_game_clock_start` | string | Verify timing or provenance | 1.1% | Structured value or free text (900 observed) | Game time at the beginning of a given drive. |
| `drive_game_clock_end` | string | After snap / retrospective | 1.1% | Structured value or free text (899 observed) | Game time at the end of a given drive. |
| `drive_start_yard_line` | string | Verify timing or provenance | 1.2% | Structured value or free text (1,569 observed) | String indicating where a given drive started consisting of team half and yard line number. |
| `drive_end_yard_line` | string | After snap / retrospective | 1.2% | Structured value or free text (1,569 observed) | String indicating where a given drive ended consisting of team half and yard line number. |
| `drive_play_id_started` | double | Key / grouping | 1.1% | Identifier or entity label (4,628 observed) | Play_id of the first play in the given drive. |
| `drive_play_id_ended` | double | Key / grouping | 1.1% | Identifier or entity label (4,788 observed) | Play_id of the last play in the given drive. |
| `away_score` | int32 | After snap / retrospective | 0.0% | `0` to `59` | Total points scored by the away team. |
| `home_score` | int32 | After snap / retrospective | 0.0% | `0` to `70` | Total points scored by the home team. |
| `location` | string | Before snap | 0.0% | `"Home"`, `"Neutral"` | Either 'Home' o 'Neutral' indicating if the home team played at home or at a neutral site. |
| `result` | int32 | After snap / retrospective | 0.0% | `-40` to `50` | Equals home_score - away_score and means the game outcome from the perspective of the home team. |
| `total` | int32 | After snap / retrospective | 0.0% | `3` to `96` | Equals home_score + away_score and means the total points scored in the given game. |
| `spread_line` | double | Before snap | 0.0% | `-17.0` to `20.5` | The closing spread line for the game. A positive number means the home team was favored by that many points, a negative number means the away team was favored by that many points. (Source: Pro-Football-Reference) |
| `total_line` | double | Before snap | 0.0% | `28.5` to `57.5` | The closing total line for the game. (Source: Pro-Football-Reference) |
| `div_game` | int32 | Before snap | 0.0% | `0`, `1` | Binary indicator for if the given game was a division game. |
| `roof` | string | Before snap | 0.0% | `"closed"`, `"dome"`, `"open"`, `"outdoors"` | One of 'dome', 'outdoors', 'closed', 'open' indicating indicating the roof status of the stadium the game was played in. (Source: Pro-Football-Reference) |
| `surface` | string | Before snap | 0.0% | `""`, `"a_turf"`, `"astroturf"`, `"fieldturf"`, `"grass"`, `"grass "`, `"matrixturf"`, `"sportturf"` | What type of ground the game was played on. (Source: Pro-Football-Reference) |
| `temp` | int32 | Before snap | 44.9% | `-4.0` to `93.0` | The temperature at the stadium only for 'roof' = 'outdoors' or 'open'.(Source: Pro-Football-Reference) |
| `wind` | int32 | Before snap | 44.9% | `0.0` to `44.0` | The speed of the wind in miles/hour only for 'roof' = 'outdoors' or 'open'. (Source: Pro-Football-Reference) |
| `home_coach` | string | Before snap | 0.0% | `"Aaron Glenn"`, `"Andy Reid"`, `"Antonio Pierce"`, `"Arthur Smith"`, `"Ben Johnson"`, `"Bill Belichick"`, `"Brandon Staley"`, `"Brian Callahan"`, `"Brian Daboll"`, `"Brian Flores"`, `"Brian Schottenheimer"`, `"Bruce Arians"`, `"Chris Tabor"`, `"Dan Campbell"`, `"Dan Quinn"`, `"Darrell Bevell"`, `"Dave Canales"`, `"David Culley"`, `"DeMeco Ryans"`, `"Dennis Allen"`, `"Doug Pederson"`, `"Frank Reich"`, `"Giff Smith"`, `"Jay Rosburg"`, `"Jeff Hafley"`, `"Jeff Saturday"`, `"Jerod Mayo"`, `"Jesse Minter"`, `"Jim Harbaugh"`, `"Joe Brady"`, `"Joe Judge"`, `"John Harbaugh"`, `"Jon Gruden"`, `"Jonathan Gannon"`, `"Josh McDaniels"`, `"Kellen Moore"`, `"Kevin O'Connell"`, `"Kevin Stefanski"`, `"Kliff Kingsbury"`, `"Klint Kubiak"`, `"Kyle Shanahan"`, `"Liam Coen"`, `"Lovie Smith"`, `"Matt Eberflus"`, `"Matt LaFleur"`, `"Matt Nagy"`, `"Matt Rhule"`, `"Mike LaFleur"`, `"Mike Macdonald"`, `"Mike McCarthy"`, `"Mike McDaniel"`, `"Mike Tomlin"`, `"Mike Vrabel"`, `"Mike Zimmer"`, `"Nathaniel Hackett"`, `"Nick Sirianni"`, `"Pete Carroll"`, `"Raheem Morris"`, `"Rich Bisaccia"`, `"Robert Saleh"`, `"Ron Rivera"`, `"Sean McDermott"`, `"Sean McVay"`, `"Sean Payton"`, `"Shane Steichen"`, `"Steve Wilks"`, `"Todd Bowles"`, `"Todd Monken"`, `"Urban Meyer"`, `"Vic Fangio"`, `"Zac Taylor"` | First and last name of the home team coach. (Source: Pro-Football-Reference) |
| `away_coach` | string | Before snap | 0.0% | `"Aaron Glenn"`, `"Andy Reid"`, `"Antonio Pierce"`, `"Arthur Smith"`, `"Ben Johnson"`, `"Bill Belichick"`, `"Brandon Staley"`, `"Brian Callahan"`, `"Brian Daboll"`, `"Brian Flores"`, `"Brian Schottenheimer"`, `"Bruce Arians"`, `"Chris Tabor"`, `"Dan Campbell"`, `"Dan Quinn"`, `"Darrell Bevell"`, `"Dave Canales"`, `"David Culley"`, `"DeMeco Ryans"`, `"Dennis Allen"`, `"Doug Pederson"`, `"Frank Reich"`, `"Giff Smith"`, `"Jay Rosburg"`, `"Jeff Hafley"`, `"Jeff Saturday"`, `"Jerod Mayo"`, `"Jesse Minter"`, `"Jim Harbaugh"`, `"Joe Brady"`, `"Joe Judge"`, `"John Harbaugh"`, `"Jon Gruden"`, `"Jonathan Gannon"`, `"Josh McDaniels"`, `"Kellen Moore"`, `"Kevin O'Connell"`, `"Kevin Stefanski"`, `"Kliff Kingsbury"`, `"Klint Kubiak"`, `"Kyle Shanahan"`, `"Liam Coen"`, `"Lovie Smith"`, `"Matt Eberflus"`, `"Matt LaFleur"`, `"Matt Nagy"`, `"Matt Rhule"`, `"Mike LaFleur"`, `"Mike Macdonald"`, `"Mike McCarthy"`, `"Mike McDaniel"`, `"Mike Tomlin"`, `"Mike Vrabel"`, `"Mike Zimmer"`, `"Nathaniel Hackett"`, `"Nick Sirianni"`, `"Pete Carroll"`, `"Raheem Morris"`, `"Rich Bisaccia"`, `"Robert Saleh"`, `"Ron Rivera"`, `"Sean McDermott"`, `"Sean McVay"`, `"Sean Payton"`, `"Shane Steichen"`, `"Steve Wilks"`, `"Todd Bowles"`, `"Todd Monken"`, `"Urban Meyer"`, `"Vic Fangio"`, `"Zac Taylor"` | First and last name of the away team coach. (Source: Pro-Football-Reference) |
| `stadium_id` | string | Before snap | 0.0% | Identifier or entity label (41 observed) | ID of the stadium the game was played in. (Source: Pro-Football-Reference) |
| `game_stadium` | string | Before snap | 0.0% | `"AT&T Stadium"`, `"Acrisure Stadium"`, `"Allegiant Stadium"`, `"Allianz Arena"`, `"Arena Corinthians"`, `"Azteca Stadium"`, `"Bank of America Stadium"`, `"Bernabeu"`, `"Caesars Superdome"`, `"Deutsche Bank Park"`, `"Empower Field at Mile High"`, `"EverBank Stadium"`, `"FC Bayern Munich Stadium"`, `"FedExField"`, `"FirstEnergy Stadium"`, `"Ford Field"`, `"GEHA Field at Arrowhead Stadium"`, `"Gillette Stadium"`, `"Hard Rock Stadium"`, `"Heinz Field"`, `"Highmark Stadium"`, `"Huntington Bank Field"`, `"Lambeau Field"`, `"Levi's Stadium"`, `"Lincoln Financial Field"`, `"Lucas Oil Stadium"`, `"Lumen Field"`, `"M&T Bank Stadium"`, `"Maracana Stadium"`, `"Melbourne Cricket Ground"`, `"Mercedes-Benz Stadium"`, `"Mercedes-Benz Superdome"`, `"MetLife Stadium"`, `"NRG Stadium"`, `"New Era Field"`, `"Nissan Stadium"`, `"Northwest Stadium"`, `"Paul Brown Stadium"`, `"Paycor Stadium"`, `"Raymond James Stadium"`, `"Reliant Stadium"`, `"SoFi Stadium"`, `"Soldier Field"`, `"Stade de France"`, `"State Farm Stadium"`, `"TIAA Bank Stadium"`, `"Tottenham Hotspur Stadium"`, `"Tottenham Stadium"`, `"U.S. Bank Stadium"`, `"Wembley Stadium"` | Name of the stadium the game was played in. (Source: Pro-Football-Reference) |
| `aborted_play` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator if the play description indicates "Aborted". |
| `success` | double | After snap / retrospective | 1.2% | `0.0`, `1.0` | Binary indicator wheter epa &gt; 0 in the given play. |
| `passer` | string | After snap / retrospective | 54.3% | Identifier or entity label (274 observed) | Name of the dropback player (scrambles included) including plays with penalties. |
| `passer_jersey_number` | int32 | After snap / retrospective | 54.3% | Identifier or entity label (44 observed) | Jersey number of the passer. |
| `rusher` | string | After snap / retrospective | 70.4% | Identifier or entity label (820 observed) | Name of the rusher (no scrambles) including plays with penalties. |
| `rusher_jersey_number` | int32 | After snap / retrospective | 69.0% | Identifier or entity label (85 observed) | Jersey number of the rusher. |
| `receiver` | string | After snap / retrospective | 61.2% | Identifier or entity label (1,058 observed) | Name of the receiver including plays with penalties. |
| `receiver_jersey_number` | int32 | After snap / retrospective | 60.9% | Identifier or entity label (86 observed) | Jersey number of the receiver. |
| `pass` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator if the play was a pass play (sacks and scrambles included). |
| `rush` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator if the play was a rushing play. |
| `first_down` | double | After snap / retrospective | 3.0% | `0.0`, `1.0` | Binary indicator if the play ended in a first down. |
| `special` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator if "play_type" is one of "extra_point", "field_goal", "kickoff", or "punt". |
| `play` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | Binary indicator: 1 if the play was a 'normal' play (including penalties), 0 otherwise. |
| `passer_id` | string | After snap / retrospective | 54.3% | Identifier or entity label (277 observed) | ID of the player in the 'passer' column. |
| `rusher_id` | string | After snap / retrospective | 70.4% | Identifier or entity label (853 observed) | ID of the player in the 'rusher' column. |
| `receiver_id` | string | After snap / retrospective | 61.2% | Identifier or entity label (1,111 observed) | ID of the player in the 'receiver' column. |
| `name` | string | After snap / retrospective | 24.7% | Identifier or entity label (861 observed) | Name of the 'passer' if it is not 'NA', or name of the 'rusher' otherwise. |
| `jersey_number` | int32 | After snap / retrospective | 25.7% | Identifier or entity label (85 observed) | Jersey number of the player listed in the 'name' column. |
| `id` | string | After snap / retrospective | 24.7% | Identifier or entity label (895 observed) | ID of the player in the 'name' column. |
| `fantasy_player_name` | string | After snap / retrospective | 32.1% | Identifier or entity label (1,232 observed) | Name of the rusher on rush plays or receiver on pass plays (from official stats). |
| `fantasy_player_id` | string | After snap / retrospective | 32.1% | Identifier or entity label (1,295 observed) | ID of the rusher on rush plays or receiver on pass plays (from official stats). |
| `fantasy` | string | After snap / retrospective | 29.3% | Identifier or entity label (1,271 observed) | Name of the rusher on rush plays or receiver on pass plays. |
| `fantasy_id` | string | After snap / retrospective | 29.3% | Identifier or entity label (1,342 observed) | ID of the rusher on rush plays or receiver on pass plays. |
| `out_of_bounds` | double | After snap / retrospective | 0.0% | `0.0`, `1.0` | 1 if play description contains ran ob, pushed ob, or sacked ob; 0 otherwise. |
| `home_opening_kickoff` | double | Before snap | 0.0% | `0.0`, `1.0` | 1 if the home team received the opening kickoff, 0 otherwise. |
| `qb_epa` | double | After snap / retrospective | 1.2% | `-13.03121838811785` to `8.882384350989014` | Gives QB credit for EPA for up to the point where a receiver lost a fumble after a completed catch and makes EPA work more like passing yards on plays with fumbles. |
| `xyac_epa` | double | After snap / retrospective | 65.8% | `-3.1816879600764634` to `9.015522754232709` | Expected value of EPA gained after the catch, starting from where the catch was made. Zero yards after the catch would be listed as zero EPA. |
| `xyac_mean_yardage` | double | After snap / retrospective | 65.8% | `0.3031686549365986` to `23.95200535444019` | Average expected yards after the catch based on where the ball was caught. |
| `xyac_median_yardage` | double, int32 | After snap / retrospective | 65.8% | `0.0` to `36.0` | Median expected yards after the catch based on where the ball was caught. |
| `xyac_success` | double | After snap / retrospective | 65.8% | `0.01724840927636251` to `1.0` | Probability play earns positive EPA (relative to where play started) based on where ball was caught. |
| `xyac_fd` | double | After snap / retrospective | 65.8% | `0.004219530703267083` to `1.0` | Probability play earns a first down based on where the ball was caught. |
| `xpass` | double | After snap / retrospective | 23.8% | `0.006875479593873024` to `0.9985357522964478` | Probability of dropback scaled from 0 to 1. |
| `pass_oe` | double | After snap / retrospective | 25.9% | `-99.51295852661133` to `98.16215634346008` | Dropback percent over expected on a given play scaled from 0 to 100. |

## Participation

26 fields. Cache files — `pbp_participation_2021.parquet` (50,714 rows), `pbp_participation_2022.parquet` (50,150 rows), `pbp_participation_2023.parquet` (46,168 rows), `pbp_participation_2024.parquet` (45,919 rows), `pbp_participation_2025.parquet` (45,184 rows).

| Field | Arrow type | Timing for a dropback forecast | Missing | Levels or range | Description |
| --- | --- | --- | ---: | --- | --- |
| `nflverse_game_id` | string | Key / grouping | 0.0% | Identifier or entity label (1,424 observed) | nflverse identifier for games. Format is season, week, away_team, home_team |
| `old_game_id` | string | Key / grouping | 0.0% | Identifier or entity label (1,424 observed) | Legacy NFL game ID. |
| `play_id` | double, int32 | Key / grouping | 0.0% | Identifier or entity label (5,084 observed) | Numeric play id that when used with game_id and drive provides the unique identifier for a single play. |
| `possession_team` | string | Before snap | 0.0% | `""`, `"ARI"`, `"ATL"`, `"BAL"`, `"BUF"`, `"CAR"`, `"CHI"`, `"CIN"`, `"CLE"`, `"DAL"`, `"DEN"`, `"DET"`, `"GB"`, `"HOU"`, `"IND"`, `"JAX"`, `"KC"`, `"LA"`, `"LAC"`, `"LV"`, `"MIA"`, `"MIN"`, `"NE"`, `"NO"`, `"NYG"`, `"NYJ"`, `"PHI"`, `"PIT"`, `"SEA"`, `"SF"`, `"TB"`, `"TEN"`, `"WAS"` | String abbreviation for the team with possession. |
| `offense_formation` | string | At snap | 22.9% | `"EMPTY"`, `"I_FORM"`, `"JUMBO"`, `"PISTOL"`, `"SHOTGUN"`, `"SINGLEBACK"`, `"UNDER CENTER"`, `"WILDCAT"` | Formation the offense lines up in to snap the ball. |
| `offense_personnel` | string | At snap | 10.1% | Tokens (3,868 raw combinations) — `""`, `"0 RB"`, `"0 TE"`, `"0 WR"`, `"1 C"`, `"1 CB"`, `"1 DB"`, `"1 DE"`, `"1 DL"`, `"1 DT"`, `"1 FB"`, `"1 FS"`, `"1 G"`, `"1 ILB"`, `"1 K"`, `"1 LB"`, `"1 LS"`, `"1 MLB"`, `"1 NT"`, `"1 OLB"`, `"1 P"`, `"1 QB"`, `"1 RB"`, `"1 S"`, `"1 SS"`, `"1 T"`, `"1 TE"`, `"1 WR"`, `"2 C"`, `"2 CB"`, `"2 DB"`, `"2 DE"`, `"2 DL"`, `"2 DT"`, `"2 FB"`, `"2 FS"`, `"2 G"`, `"2 ILB"`, `"2 LB"`, `"2 MLB"`, `"2 OLB"`, `"2 P"`, `"2 QB"`, `"2 RB"`, `"2 SS"`, `"2 T"`, `"2 TE"`, `"2 WR"`, `"3 C"`, `"3 CB"`, `"3 DB"`, `"3 DE"`, `"3 DT"`, `"3 FS"`, `"3 G"`, `"3 ILB"`, `"3 LB"`, `"3 MLB"`, `"3 OLB"`, `"3 RB"`, `"3 SS"`, `"3 T"`, `"3 TE"`, `"3 WR"`, `"4 CB"`, `"4 DB"`, `"4 DT"`, `"4 FS"`, `"4 G"`, `"4 ILB"`, `"4 LB"`, `"4 MLB"`, `"4 OLB"`, `"4 RB"`, `"4 SS"`, `"4 T"`, `"4 TE"`, `"4 WR"`, `"5 CB"`, `"5 DB"`, `"5 G"`, `"5 LB"`, `"5 T"`, `"5 TE"`, `"5 WR"`, `"6 DB"`, `"6 OL"`, `"6 T"`, `"7 OL"`, `"8 OL"` | The positions of the offensive personnel lined up on the field for a play. |
| `defenders_in_box` | int32 | At snap | 10.9% | `0.0` to `11.0` | Number of defensive players lined up in the box at the snap. |
| `defense_personnel` | string | At snap | 10.1% | Tokens (7,506 raw combinations) — `""`, `"0 DL"`, `"0 LB"`, `"1 C"`, `"1 CB"`, `"1 DB"`, `"1 DE"`, `"1 DL"`, `"1 DT"`, `"1 FB"`, `"1 FS"`, `"1 G"`, `"1 ILB"`, `"1 K"`, `"1 LB"`, `"1 LS"`, `"1 MLB"`, `"1 NT"`, `"1 OL"`, `"1 OLB"`, `"1 P"`, `"1 QB"`, `"1 RB"`, `"1 S"`, `"1 SS"`, `"1 T"`, `"1 TE"`, `"1 WR"`, `"2 CB"`, `"2 DB"`, `"2 DE"`, `"2 DL"`, `"2 DT"`, `"2 FB"`, `"2 FS"`, `"2 ILB"`, `"2 LB"`, `"2 MLB"`, `"2 NT"`, `"2 OLB"`, `"2 RB"`, `"2 SS"`, `"2 TE"`, `"2 WR"`, `"3 CB"`, `"3 DB"`, `"3 DE"`, `"3 DL"`, `"3 DT"`, `"3 FS"`, `"3 ILB"`, `"3 LB"`, `"3 MLB"`, `"3 NT"`, `"3 OLB"`, `"3 RB"`, `"3 SS"`, `"3 TE"`, `"3 WR"`, `"4 CB"`, `"4 DB"`, `"4 DE"`, `"4 DL"`, `"4 DT"`, `"4 FS"`, `"4 ILB"`, `"4 LB"`, `"4 MLB"`, `"4 OLB"`, `"4 SS"`, `"4 WR"`, `"5 CB"`, `"5 DB"`, `"5 DE"`, `"5 DL"`, `"5 DT"`, `"5 FS"`, `"5 ILB"`, `"5 LB"`, `"5 OLB"`, `"6 CB"`, `"6 DB"`, `"6 DL"`, `"6 LB"`, `"7 DB"`, `"7 DL"`, `"8 DB"`, `"9 DB"` | The positions of the defensive personnel lined up on the field for a play. |
| `number_of_pass_rushers` | int32 | After snap / retrospective | 24.7% | `0.0` to `45.0` | Number of defensive player who rushed the passer. |
| `players_on_play` | string | At snap | 0.0% | Structured value or free text (180,537 observed) | A list of every player on the field for the play, by gsis_id |
| `offense_players` | string | At snap | 0.0% | Structured value or free text (78,188 observed) | A list of every offensive player on the field for the play, by gsis_id |
| `defense_players` | string | At snap | 0.0% | Structured value or free text (97,220 observed) | A list of every defensive player on the field for the play, by gsis_id |
| `n_offense` | int32 | At snap | 0.0% | `0` to `16` | Number of offensive players on the field for the play |
| `n_defense` | int32 | At snap | 0.0% | `0` to `22` | Number of defensive players on the field for the play |
| `ngs_air_yards` | double | After snap / retrospective | 84.4% | `-14.450000000000003` to `65.0` | Legacy column. For 2023 and prior years, reflects the distance (in yards) that the ball traveled in the air on a given passing play as tracked by NGS. Is NA for 2024 on--we advise instead using the air_yards column from nflreadr::load_pbp() moving forward. |
| `time_to_throw` | double | After snap / retrospective | 58.9% | `0.1` to `15.0` | Duration (in seconds) between the time of the ball being snapped and the time of release of a pass attempt |
| `was_pressure` | bool | After snap / retrospective | 26.2% | `false`, `true` | A boolean indicating whether or not the QB was pressured on a play |
| `route` | string | After snap / retrospective | 26.8% | `""`, `"ANGLE"`, `"CORNER"`, `"CROSS"`, `"DEEP OUT"`, `"FLAT"`, `"GO"`, `"HITCH"`, `"HITCH/CURL"`, `"IN"`, `"IN/DIG"`, `"OUT"`, `"POST"`, `"QUICK OUT"`, `"SCREEN"`, `"SHALLOW CROSS/DRAG"`, `"SLANT"`, `"SWING"`, `"TEXAS/ANGLE"`, `"WHEEL"` | A string indicating the route the primary receiver on a play took. Has the following possible values: "CORNER", "DEEP OUT", "GO", "HITCH/CURL", "IN/DIG", "POST", "QUICK OUT", "SCREEN", "SHALLOW CROSS/DRAG", "SLANT", "SWING", "TEXAS/ANGLE", "WHEEL". |
| `defense_man_zone_type` | string | After snap / retrospective | 26.2% | `""`, `"MAN_COVERAGE"`, `"ZONE_COVERAGE"` | A string indicating whether the defense was in man or zone coverage on a play |
| `defense_coverage_type` | string | After snap / retrospective | 55.5% | `"2_MAN"`, `"BLOWN"`, `"COMBO"`, `"COVER_0"`, `"COVER_1"`, `"COVER_2"`, `"COVER_3"`, `"COVER_4"`, `"COVER_6"`, `"COVER_9"`, `"PREVENT"` | A string indicating what type of cover the defense was in on a play. Has one of the following values: "COVER_0", "COVER_1", "COVER_2", "2_MAN", "COVER_3", "COVER_4", "COVER_6", "COVER_9", "COMBO", "BLOWN". |
| `offense_names` | string | At snap | 42.4% | Structured value or free text (40,970 observed) | A string listing all of the names of offensive players in the order of their gsis_ids in offense_players. Column absent in 2021, 2022. |
| `defense_names` | string | At snap | 42.4% | Structured value or free text (52,430 observed) | A string listing all of the names of defensive players in the order of their gsis_ids in defense_players. Column absent in 2021, 2022. |
| `offense_positions` | string | At snap | 42.4% | Tokens (3,726 raw combinations) — `"C"`, `"CB"`, `"DB"`, `"DE"`, `"DT"`, `"FB"`, `"FS"`, `"G"`, `"ILB"`, `"K"`, `"LB"`, `"LS"`, `"MLB"`, `"NT"`, `"OLB"`, `"P"`, `"QB"`, `"RB"`, `"S"`, `"SS"`, `"T"`, `"TE"`, `"WR"` | A string listing all of the positions of offensive players in the order of their gsis_ids in offense_players. Column absent in 2021, 2022. |
| `defense_positions` | string | At snap | 42.4% | Tokens (7,367 raw combinations) — `"C"`, `"CB"`, `"DB"`, `"DE"`, `"DT"`, `"FB"`, `"FS"`, `"G"`, `"ILB"`, `"K"`, `"LB"`, `"LS"`, `"MLB"`, `"NT"`, `"OLB"`, `"P"`, `"QB"`, `"RB"`, `"S"`, `"SS"`, `"T"`, `"TE"`, `"WR"` | A string listing all of the positions of defensive players in the order of their gsis_ids in defense_players. Column absent in 2021, 2022. |
| `offense_numbers` | string | At snap | 42.4% | Tokens (40,884 raw combinations) — `"0"`, `"1"`, `"10"`, `"11"`, `"12"`, `"13"`, `"14"`, `"15"`, `"16"`, `"17"`, `"18"`, `"19"`, `"2"`, `"20"`, `"21"`, `"22"`, `"23"`, `"24"`, `"25"`, `"26"`, `"27"`, `"28"`, `"29"`, `"3"`, `"30"`, `"31"`, `"32"`, `"33"`, `"34"`, `"35"`, `"36"`, `"37"`, `"38"`, `"39"`, `"4"`, `"40"`, `"41"`, `"42"`, `"43"`, `"44"`, `"45"`, `"46"`, `"47"`, `"48"`, `"49"`, `"5"`, `"50"`, `"51"`, `"52"`, `"53"`, `"54"`, `"55"`, `"56"`, `"57"`, `"58"`, `"59"`, `"6"`, `"60"`, `"61"`, `"62"`, `"63"`, `"64"`, `"65"`, `"66"`, `"67"`, `"68"`, `"69"`, `"7"`, `"70"`, `"71"`, `"72"`, `"73"`, `"74"`, `"75"`, `"76"`, `"77"`, `"78"`, `"79"`, `"8"`, `"80"`, `"81"`, `"82"`, `"83"`, `"84"`, `"85"`, `"86"`, `"87"`, `"88"`, `"89"`, `"9"`, `"90"`, `"91"`, `"92"`, `"93"`, `"94"`, `"95"`, `"96"`, `"97"`, `"98"`, `"99"` | A string listing all of the numbers of offensive players in the order of their gsis_ids in offense_players. Column absent in 2021, 2022. |
| `defense_numbers` | string | At snap | 42.4% | Tokens (52,371 raw combinations) — `"0"`, `"1"`, `"10"`, `"11"`, `"12"`, `"13"`, `"14"`, `"15"`, `"16"`, `"17"`, `"18"`, `"19"`, `"2"`, `"20"`, `"21"`, `"22"`, `"23"`, `"24"`, `"25"`, `"26"`, `"27"`, `"28"`, `"29"`, `"3"`, `"30"`, `"31"`, `"32"`, `"33"`, `"34"`, `"35"`, `"36"`, `"37"`, `"38"`, `"39"`, `"4"`, `"40"`, `"41"`, `"42"`, `"43"`, `"44"`, `"45"`, `"46"`, `"47"`, `"48"`, `"49"`, `"5"`, `"50"`, `"51"`, `"52"`, `"53"`, `"54"`, `"55"`, `"56"`, `"57"`, `"58"`, `"59"`, `"6"`, `"61"`, `"62"`, `"63"`, `"64"`, `"66"`, `"67"`, `"68"`, `"69"`, `"7"`, `"70"`, `"71"`, `"72"`, `"73"`, `"74"`, `"75"`, `"76"`, `"77"`, `"78"`, `"79"`, `"8"`, `"80"`, `"81"`, `"82"`, `"83"`, `"84"`, `"85"`, `"86"`, `"87"`, `"88"`, `"89"`, `"9"`, `"90"`, `"91"`, `"92"`, `"93"`, `"94"`, `"95"`, `"96"`, `"97"`, `"98"`, `"99"` | A string listing all of the numbers of defensive players in the order of their gsis_ids in defense_players. Column absent in 2021, 2022. |

## Historical processed

14 fields. Cache files — `full.parquet` (55,528 rows), `test.parquet` (19,103 rows), `train.parquet` (36,425 rows).

Domains and missing rates use `full.parquet` because it already contains both splits.

| Field | Arrow type | Timing for a dropback forecast | Missing | Levels or range | Description |
| --- | --- | --- | ---: | --- | --- |
| `game_id` | large_string | Key / grouping | 0.0% | Identifier or entity label (815 observed) | Ten digit identifier for NFL game. |
| `play_id` | double | Key / grouping | 0.0% | Identifier or entity label (4,742 observed) | Numeric play id that when used with game_id and drive provides the unique identifier for a single play. |
| `season` | int32 | Before snap | 0.0% | `2021` to `2023` | 4 digit number indicating to which season the game belongs to. |
| `week` | int32 | Before snap | 0.0% | `1` to `18` | Season week. |
| `posteam` | large_string | Before snap | 0.0% | [NFL team codes](#nfl-team-codes) | String abbreviation for the team with possession. |
| `defteam` | large_string | Before snap | 0.0% | [NFL team codes](#nfl-team-codes) | String abbreviation for the team on defense. |
| `play_category` | large_string | After snap / retrospective | 0.0% | `"Pass-Deep"`, `"Pass-Short"`, `"Run"` | Retrospective label. Passes tagged deep become Pass-Deep. Other passes, including missing pass length, become Pass-Short. Runs become Run. |
| `coverage` | large_string | After snap / retrospective | 0.0% | `"2-Man"`, `"Cover-0"`, `"Cover-1"`, `"Cover-2"`, `"Cover-3"`, `"Cover-4"`, `"Cover-6"` | Display labels for the seven accepted raw coverage tags. |
| `yardline_100` | double | Before snap | 0.0% | `1.0` to `99.0` | Yards to the opponent goal line, clipped to 1–99 by the legacy generator. |
| `net_quality_z` | double | Before snap | 0.0% | `-3.6308316369574385` to `4.518402018244398` | Legacy prior-game team-quality measure standardized on 2021–22. Its formula depends on the generator revision that created the cache. |
| `yards_gained` | double | Target | 0.0% | `-24.0` to `98.0` | Numeric yards gained (or lost) by the possessing team, excluding yards gained via fumble recoveries and laterals. |
| `down` | double | Before snap | 0.1% | `1.0`, `2.0`, `3.0`, `4.0` | The down for the given play. |
| `ydstogo` | double | Before snap | 0.0% | `0.0` to `39.0` | Numeric yards in distance from either the first down marker or the endzone in goal down situations. |
| `shotgun` | double | At snap | 0.0% | `0.0`, `1.0` | Binary indicator for whether or not the play was in shotgun formation. |

[nflverse play-by-play dictionary](https://raw.githubusercontent.com/nflverse/nflreadr/23f915a5be30415aeaa0c5c80cd23b2c69cda122/data-raw/dictionary_pbp.csv) · [nflverse participation dictionary](https://raw.githubusercontent.com/nflverse/nflreadr/23f915a5be30415aeaa0c5c80cd23b2c69cda122/data-raw/dictionary_participation.csv)
