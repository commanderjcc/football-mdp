# Developmental two-possession benchmark (#76)

This is a partial diagnostic, not a full-regulation validation and not grounds to close #76. It tests the plumbing on real nflverse data and shows where a clean evaluation remains necessary. `results.json` records the exact input SHA-256 digests, seeds and batch-level results. Input snapshots are not committed.

## Reproduce

Download the 2021–2024 nflverse PBP files and build `data/dataset/scrimmage.parquet` using the repository's data and kernel instructions. Download `cells.npz` and `conjugate.npz` from the `transition-kernel-2022-23` release. Use snapshots matching the recorded hashes; current upstream files may differ.

```sh
uv sync --locked --python 3.12
uv run python scripts/transition/benchmark_76.py \
  --raw-root data/raw --dataset data/dataset/scrimmage.parquet \
  --kernel-dir data/kernel --games 40 --draws 4 --batches 2 \
  --seed 76 --output reports/regulation-benchmark/results.json
```

The committed run used the same inputs from the local shared cache. A rerun with identical hashes should reproduce the JSON; statistical library versions are pinned in `uv.lock`.

## Results and meaning

* Kickoffs: refit on 2021–23 plus 2024 weeks 1–9; assess 1,438 clean, resolvable kicks in 147 games in weeks 10 onward. The script asserts disjoint game IDs. The full endpoint model's joint log loss is 2.099 nats against 2.062 for the action/rules baseline. This assessment was already used in the original kickoff study, so it is developmental, not an untouched final test. It excludes penalties and unresolved endpoints; clock scoring covers 1,432 kicks and lists excluded timing reasons. The model is restricted to the traditional and dynamic-2024 rule eras.
* Tries: 2021–23 counts predict 94.55% extra-point success against 95.62% on 1,302 2024 attempts, and 50.95% two-point success against 40.54% on 148 attempts. Outcome counts are in the JSON. Defensive returns are collapsed by the model; the policy in the rollout always chooses an extra point. The packaged 2021–25 try artifact is deliberately replaced for this run.
* Fourth down: among 3,790 eligible 2024 decisions, observed go/punt/field goal counts are 803/1,932/1,055; one policy sample on those same states gives 795/1,979/1,016. For the first 300 observed go attempts, 161 converted; 132 of 255 eligible simulated attempts converted with go forced. The remaining 45 simulated plays had a foul and were excluded, including 23 that replayed fourth down. These are descriptive, not significance tests; penalized/no-play decisions are omitted, and this does not yet stratify by clock, distance or field position.
* Continuous paths: 40 deterministic game starts, four fixed kernel draws and two independent batches give 320 completed two-possession paths. The script records the first three possession starts, including team, scores, clock, field position and team timeouts, in one example per batch. It carries the state through intervening tries and kickoffs; it does not reset to the observed next drive. This is a continuity exercise, not a comparison with real subsequent drive outcomes. The cohort is the first eligible kickoff-start first snap per game, sorted by game ID; it is not a random or representative sample.
* For the second-possession starting yardline mean, within-draw batch variance was 4.10 square yards and variance of the four draw means was 2.53. The latter includes finite-simulation noise (roughly within variance divided by two); these few draws and batches cannot resolve parameter variation. They do not represent uncertainty in the fixed kicking, penalty, policy or clock models.

## Provenance and limits

The scrimmage kernel and its conjugate heads were fitted on 2022–23, with selection on 2024. The ordinary and fourth-down policy is fit on 2021–23 from the prepared dataset and PBP; its imputed call labels inherit the prepared dataset's provenance and are not independently refitted here. The between-play clock and its tempo/timeout policy use the packaged 2022–23 fit, selected on 2024. The rollout uses packaged field goal, punt, kickoff and penalty models that include 2024, and the kicking model's default 2025 context date; thus rollout outcomes are in-sample for those components. The standalone kickoff model is refitted on the earlier split; the standalone and rollout try model is refitted on 2021–23. No claim of a clean full-system holdout is made.

The run stops on the start of a third possession or at the half; it does not simulate Q1–Q4, estimate regulation score distributions, compare next drives to observed data, or handle overtime. Kick and try penalties, defensive try returns, blocked field-goal returns and free-kick rules remain incomplete (#80). The kickoff and try checks do not assess choice policies. The fixed field-goal timing fallback itself uses 2021–25 data, another reason this is not a held-out whole-system test. Future work needs a verified same-rules holdout, independently fitted artifacts and policies, exclusions/attrition for every cohort, real next-possession comparisons, stratified fourth-down and clock checks, and enough repeated draws to separate parameter variation from Monte Carlo noise.
