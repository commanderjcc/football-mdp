The reduced NFL transition study needs game-specific offense side, playing surface and roof context, with neutral overrides and missing fields preserved. This adds a standalone nflverse schedule enrichment and a reproducible fixed stadium ablation.

The 2021–2023 fit / 2024 retrospective holdout covers 34,358 matched plays in 285 games. Field/action NLL was 2.513672 and stadium NLL was 2.515554, a +0.001882 nats/play difference with game-bootstrap 95% interval [+0.001048, +0.002785]. The control remains favored. The report includes support by action and venue category, source fingerprints, provenance and licensing notes.

The audit checks shared stadiums, displaced and neutral games, per-game retractable roof status and missing surface values. It documents a stale Nissan Stadium grass label for 2023–2024 and the absence of reported open-roof games in the 2024 holdout. The implementation preserves the supplied labels and unknowns.

Validation passes the locked Python 3.12 suite (156 tests), Ruff and diff checks. Re-running the probe produced byte-identical results. Third-party raw data are excluded from the commit.

This feature targets the integration branch for parent PR #9.

Reviewed with sol-loop: 1 round with GPT-6.1 Sol on medium. Sol verdict: approved. No findings or behavior changes. The earlier GPT-6.2 Sol attempt failed on usage quota before findings and was cancelled. Review usage and actual account route were not exposed.

Created with GPT-6.2 Sol and GPT-6.1 Sol in Codex through T3 Code. Reviewed by GPT-6.1 Sol in Codex.
