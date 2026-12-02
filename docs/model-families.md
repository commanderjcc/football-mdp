# Working with both model families

The repository has one installation and two independent model implementations.
Their event names, gain bins, fitting cohorts, and prediction interfaces differ;
there is no automatic conversion or implied score comparison. Select a family
explicitly and use that family's contract and artifacts together.

## Explainable

Implementation: `src/football_transition/explainable/`. Training and acquisition
instructions are in [the guide](explainable/README.md). The retained research
reference uses tables, shallow trees and additive spline distributions; the
follow-up feature studies did not justify replacing it. See the [review
guide](explainable/review_guide.md) for detailed recommendations.

New runs and prepared datasets use `experiments/explainable/` and
`data/explainable/`, including separate raw acquisition. All `--root` arguments
refer to the repository root. Report scripts live in `scripts/explainable/` and
write to `docs/explainable/`. Both trackers omit the other family's runs.

```python
from pathlib import Path
from football_transition.explainable.kernel import TransitionKernel

kernel = TransitionKernel.load(Path.cwd(), "YOUR_NEW_EXPLAINABLE_RUN_ID")
probabilities = kernel.distribution("run", 55)
explanation = kernel.explain("run", 55)
```

To inspect the original measured explainable model, keep its original workspace
or exact archive with its original `data/` and `experiments/` layout. Use an
explicit legacy read; do not move its files into a new run and rewrite manifests:

```python
original_workspace = Path("/path/to/original-explainable-workspace")
kernel = TransitionKernel.load_legacy(
    original_workspace, "20261129T030655-da3f20de6f"
)
```

The equivalent CLI is:

```sh
uv run football-explainable-sample --root /path/to/original-explainable-workspace \
  --legacy --run-id 20261129T030655-da3f20de6f --action run --yardline 55
```

Both loading paths verify the registered dataset, source archive, and model/donor
hashes before deserializing trusted local bytes. The scoped decoder remaps the
original explainable class names only for that read. It never changes
`sys.modules` or the predictive class definitions. It supports the locked joblib
version and compressed or uncompressed files. Serialized models are executable
Python; hashes establish integrity, not trust in an unknown publisher.

[The original artifact index](explainable/artifact_index.json) retains paths and
hashes relative to the **original** explainable workspace, as do archived JSON and
HTML reports. Those references are evidence, not paths to new integrated runs.
Their bytes and all predictive reports are preserved. New explainable dataset
identities change with their path/recipe provenance; do not mix new and old runs
as if they were identical experiments. Original studies can be reproduced with
their recorded source archives; running updated report scripts requires a
matching new-layout set of runs, rather than an old report's bare run ID.

## Predictive

Implementation: `src/football_transition/predictive/`; regression tests and helper
scripts live in `tests/predictive/` and `scripts/predictive/`. Public entries are
`from football_transition.predictive import Kernel, load_model`. Imports and
module commands use `football_transition.predictive.*`, just as the explainable
family uses `football_transition.explainable.*`. The package root contains no
model implementation.

Use `load_model(path)` for trusted original or current predictive joblib files.
The scoped decoder maps historical `football_transition.models`, `.sampling`,
and other serialized class paths into `football_transition.predictive.*` without
changing global imports. It supports compressed numpy-backed files and paths
serialized by newer Python versions. Original
artifact bytes and workspace-relative data/run paths are preserved; original
source archives remain available for historical reproduction.

The corrected research reference is identified by
[`reports/chronology-v3/candidate.json`](../reports/chronology-v3/candidate.json).
The older v1/v2 labels are superseded: use [the chronology guide](chronology-correction.md)
and corrected candidate, rather than the old default deployment pointer.

```python
import json
from pathlib import Path
from football_transition.predictive import load_model

root = Path.cwd()
metadata = json.loads((root / "reports/chronology-v3/candidate.json").read_text())
# Restore the exact original archive under root first. Verify its run:
# uv run football-predictive-exp verify RUN_ID
kernel = load_model(root / metadata["kernel_path"])  # trusted local bytes only
outcome = kernel.sample({"action": "run", "yardline_100": 55}, seed=42)[0]
```

Explicit CLI commands `football-predictive-data`, `football-predictive-train`,
`football-predictive-sample`, and `football-predictive-exp` retain the existing
predictive behavior. Its studies write `reports/` and retain versioned datasets
and separate candidate artifacts. Timing and exact-yard research candidates have
their own APIs and support guards; see [timing](timing-v4.md), [exact yards](exact-yards-v5.md),
and [support repair](support-repair-v6.md).

## Review history

PR #9 integrates both families and supersedes the former predictive stack #3–#8.
The integration is a merge commit preserving both implementation histories.
This replaces parallel incompatible top-level modules with a co-installable tree;
no old experiment result is reinterpreted as a new comparison. See the
[repository README](../README.md) for the navigation entry point and shared checks.

## Integration verification

Both existing regression suites and the cross-family checks pass in one process
(155 tests). The actual original saved explainable model loads after verifying
its original registered hashes. Its probabilities and labels are exactly equal
to the original implementation at five actions × three field positions. The
legacy decoder is also exercised with compressed and uncompressed numpy-backed
fixtures while predictive imports remain loaded. The original predictive kernel
also loads with its recorded model hash intact, producing 27 exactly matching
seeded outcomes across nine action/field contexts after the move.

The 94 committed predictive report files and 19 explainable JSON/HTML evidence
files match their source branches byte for byte. Markdown guides and executable
examples have been updated for the integrated layout. No models were refitted and
no new season predictions were produced for this integration.
