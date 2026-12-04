# Scrimmage penalty model evaluation protocol

The unit is one regulation play-by-play opportunity with a run, a pass, or a
flagged `no_play` record. The cohort uses archived 2021–2025 nflverse parquet
files. It excludes kicks, tries, kneels, spikes and deleted plays using the
structured flags and narrative evidence for nullified snaps. A kick's
pre-snap whistle with no formation or kick marker can be indistinguishable
from a scrimmage whistle in PBP.

A clean label is a no-flag record or a resolvable single flag with complete
down, distance, field position and team context. Offsetting, multi-flag and
unresolved records count in cohort coverage and are excluded from fitting and
scoring. Declined-only records with a recoverable flag count as fouls. The
pre-snap law scores every clean opportunity. The live law models foul family
conditional on a snap. A scrimmage snap without identifiable call depth,
such as a sack, remains in an internal unknown call group. A no-play whistle
does not supply a historical call. Read the [catalogue and labeling
rules](../../src/football_transition/penalty/README.md) for the projections
from rulebook fouls to modeled families.

## Chronology and selection

- Fit each candidate on 2021–2023. Score each stage on 2024 and select the
  contextual candidate with the smallest family log loss for that stage.
- Compare L2 multinomial logistic regression at `C = 0.1, 1` with smoothed
  empirical cells at prior strengths 50 and 200. Both use down, distance,
  field position and home offense, plus call for the live stage. The cells
  shrink toward pooled rates, with an intermediate call-specific prior in
  the live stage. Logistic regression uses additive one-hot terms. The
  context-free reference uses one-half pseudocount per family, including none.
- For the probability of a foul family, sum over its possible yardages.
  The live log-loss metric assigns zero live-stage contribution to pre-snap
  whistles for the per-opportunity view. The report also gives the
  conditional live log loss per snap. A paired 2,000-replicate game
  bootstrap with seed 42 estimates the 95% percentile interval for
  model minus baseline log loss per opportunity. Calibration compares
  observed and predicted flag rates by home/away for both stages and by
  observed offensive call for live snaps.
- Open 2025 after choosing and fitting the candidates and reference on the
  development split. Score the frozen 2021–2023 models once. Refit the
  selected specifications on 2021–2024 for the package. Estimate the DPI
  spot-yard histogram from the 2021–2024 accepted flags with usable enforcement
  yards. Score family hazards separately from this yardage approximation.
- Estimate the share of accepted offensive holding and grounding fouls that
  were own-end-zone safeties from the same 2021–2024 records, binned by yards
  to the offense's own goal line with a Jeffreys half-count. The report gives
  the 2025 counts for each bin as a check, not a scored comparison.

Reproduce with the archived files identified by SHA-256 in
[results.json](results.json).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -I \
  -m football_transition.penalty.train --raw-root data/raw \
  --output src/football_transition/penalty/penalty_model.json \
  --report reports/penalty/results.json
```
