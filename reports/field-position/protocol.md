# Field-position comparison protocol

Fit on complete 2021–2023 nflverse games and score on 2024 games, including
regular season and playoffs. This is a retrospective feature holdout. The
2024 season has already served as validation elsewhere in the project. Keep
the 2025 test out of this study and leave full-model training for later.

- **Cohort.** Ordinary runs and dropbacks, with sacks, scrambles and turnovers.
  Exclude nullified or penalty-flagged plays, deleted rows, kneels, spikes,
  tries, and actual kicking plays. Keep records with unavailable labels in the
  adapter and count their coverage. Fit and compare both models on identical
  plays with a supported event, gain bin and valid starting coordinate.
- **Primary target.** The existing explainable event and gain bins. Use the
  observed broad action family as the control. Score the joint target in
  nats per play. Also report event-only NLL on those same matched rows by
  summing the probabilities of all gain bins for each event.
- **Models.** The action-only multinomial table adds 0.5 counts per
  non-penalty event/gain class. The field-position variant pools the same
  table as 50 prior plays into each action-by-distance band. Fixed bands in
  yards to the opponent end zone are 1–5, 6–10, 11–20, 21–50, 51–80,
  81–95 and 96–99. Both models use the same outcome support. Train no
  further models or compare other cutoffs on 2024.
- **Decision and diagnostics.** Evidence for using the feature requires a
  strictly negative upper 95% game-bootstrap confidence limit for the paired
  joint-NLL difference. Resample whole holdout games 2,000 times with seed
  20241201. Report runs, dropbacks, at most 20 yards to score, 90 or more
  yards to score, and observed sacks, scrambles, interceptions and lost
  fumbles. These overlapping subgroups are descriptive.
