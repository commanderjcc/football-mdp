# Timing feasibility and a conditional game-clock portfolio

This research artifact models only clean, uncensored, supported rule-stop
**game-clock observations**. It is not a validated elapsed-live-play model and
not a complete game timing law. See [the audit and results](../reports/timing-v4/results.md).

The data preserve three distinct quantities:

- Game-clock differences, qualified by stopped-clock rules and corrected NFL
  chronology, are used for the learned head. Period-end censored labels and
  penalty/review/ambiguous records are excluded. Coarse zero readings are retained.
- UTC event timestamp differences remain untruncated audit proxies. Source
  semantics and observed anomalies do not justify calling them snap-to-whistle
  durations. No elapsed-live-play model is fitted.
- Between-play/huddle/controller runoff is unmodeled. Ordinary run, completion
  or out-of-bounds clock differences are never used as live-duration substitutes.

Tries have deterministic zero game-clock consumption in a separate rule branch;
they do not pad learned-head scores. No qualified pre-2025 observation exceeds
40 seconds. That does not identify the longer tail; wide-bin smoothing there is
an explicit forecast assumption. The old UTC `.25..40` filter removes both
possible fast plays and anomalous long intervals and is not a source validation.

Three small heads and one earlier-calibrated blend were compared on matched
pre-2025 chronological development folds, using one CPU thread. Support requires
50 training and 20 earlier-calibration labels per action/event cell, plus a seen
kickoff rule regime. The unseen 2024 kickoff regime is not claimed as covered.
The boosted head improves proper scores on the supported cohorts. This is
retrospective development evidence, not a new untouched final test.

```python
import json
from pathlib import Path
from football_transition.predictive import load_model

metadata = json.loads(Path('reports/timing-v4/candidate.json').read_text())
portfolio = load_model(metadata['path'])  # trusted local artifact
result = portfolio.sample({'action': 'dropback', 'yardline_100': 50}, seed=9)[0]
```

Only pre-snap physical inputs are supplied. The original corrected mechanism
kernel samples the event first; the timing head then conditions on that generated
event. Unknown action/event/rule cells, unresolved mechanisms, missing source
quality and unverified punt crossings return `game_clock_seconds=None` and
`requires_timing_resolution=True`; there is no UTC/wall fallback. The result's
mechanism source record is distinct from timing-model provenance.

`live_seconds`, `elapsed_live_seconds` and `between_play_runoff` remain `None`.
A separately named unvalidated timestamp proxy can be inspected but must not
replace those unknown quantities. The MDP must supply clock clamping, period and
controller policy rules. Timing support does not identify penalty hazards or
ready-for-play/intended-action exposure denominators.

The saved portfolio trains through 2022 and calibrates on 2023; it is assessed on
2024 where support exists. No 2025 timing rows are used. V1/v2/v3 weights, bundles,
reports and datasets remain preserved. The new bundle is independently versioned
and not automatically deployed.

```sh
# Dataset/protocol are already registered and declared; reruns verify integrity.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.timing_v4_research run
uv run python -m football_transition.predictive.timing_v4_artifact
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.timing_v4_report
```

Reproduction needs the exact local data/artifacts named in the manifests;
Git alone does not store ignored binaries. One serialization failure is retained
in the tracker; the replacement has a stable import path and a fresh-process
load/sample verification.
