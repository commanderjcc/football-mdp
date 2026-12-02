# MDP-optimized NFL transitions

The model under development uses `football_transition.mdp_optimized` as its
Python package. The feature modules and evaluation reports are available now.
Fitting the combined transition model is a separate phase.

Feature folders hold named strategies. Add another module to the same folder
when comparing a different approach for that feature.

| Strategy module under `football_transition.mdp_optimized` | Feature study |
| --- | --- |
| `team_strength.opponent_adjusted_rolling` | [Pregame offense and defense ratings](../reports/team-strength/results.md) |
| `field_position.chronological_endpoints` | [Field position and ordinary-play outcomes](../reports/field-position/results.md) |
| `offensive_actions.bdb_route_rules` | [Interior and outside runs, screens, and short and long passes](../reports/offensive-actions/results.md) |
| `defensive_actions.bdb_ngs_chart_rules` | [Man, zone, pressure, run focus, and Prevent](../reports/defensive-actions/results.md) |
| `weather.nflverse_game_weather` | [Weather exposure](../reports/weather/results.md) |
| `stadium.nflverse_schedule` | [Game venue, roof, and surface](../reports/stadium/README.md) |
| `playcall_audit` | [Initial play call feasibility audit](../reports/playcall-feasibility/results.md) |
