"""Summarize the bounded pre-snap batch; never score 2025 or change its artifact."""
from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from football_transition.explainable.artifacts import load_model
from football_transition.explainable.context_experiments import tail_calibration
from football_transition.explainable.evaluation import evaluate
from football_transition.explainable.tracking import Run, digest, verify, write_json


def report(root: Path) -> None:
    root = root.resolve()
    output = root/ "experiments/explainable"
    summary = json.loads((output/"presnap_summary.json").read_text())
    dataset = json.loads((root/"data/explainable/presnap/manifest.json").read_text())
    control = json.loads((output/"presnap_control_summary.json").read_text())
    summary["matched_control"] = control
    frame = pd.read_parquet(root/"data/explainable/presnap/plays.parquet")
    validation = frame.loc[frame.season.eq(2024)].reset_index(drop=True)
    original_selection = json.loads((root/"experiments/explainable/selection.json").read_text())
    old_run = root/ "experiments/explainable"/original_selection["winner"]["run_id"]
    errors = verify(root, old_run)
    if errors:
        raise ValueError(f"Original artifact changed: {errors}")
    old_model = load_model(old_run/"model.joblib")
    # This is the frozen PRE-2024 validation model, not the refit evaluated on2025.
    # Selection used 2024, so explicitly call this retrospective and nonindependent.
    with Run(root, name="presnap-v1/frozen-original-2024-covered-diagnostic", dataset=dataset,
             config={"batch": "presnap-v1", "role": "supplemental retrospective diagnostic, never ranked",
                     "original_model_run": old_run.name, "original_model_sha256": digest(old_run/"model.joblib"),
                     "training": "original2018-2023, broader than new2020-2023 complete-case training",
                     "selection_caveat": "original model selection already examined2024; not independent evidence"},
             splits={"train": list(range(2018, 2024)), "validation": [2024],
                     "coverage": "identical2024 complete-case run/dropback rows as feature ablations"},
             features=["action", "yardline_100"]) as diagnostic:
        metrics, scores = evaluate(old_model, validation)
        tails, tail_scores = tail_calibration(old_model, validation)
        write_json(diagnostic.path/"validation_metrics.json", metrics)
        write_json(diagnostic.path/"tail_calibration.json", tails)
        scores.to_parquet(diagnostic.path/"validation_scores.parquet", index=False)
        tail_scores.to_parquet(diagnostic.path/"tail_scores.parquet", index=False)
        for f in ["validation_metrics.json", "tail_calibration.json", "validation_scores.parquet", "tail_scores.parquet"]:
            diagnostic.artifact(diagnostic.path/f)
        diagnostic.log_metrics({"validation_nll": metrics["joint_nll"]})
    summary["frozen_original_diagnostic"] = {"run_id": diagnostic.path.name, "source_model_run": old_run.name,
                                              "metrics": metrics, "source_model_sha256": digest(old_run/"model.joblib")}
    docs = root/ "docs/explainable"
    write_json(docs/"presnap_benchmark.json", summary)
    write_json(docs/"presnap_dataset.json", dataset)
    baseline = next(r for r in summary["results"] if r["candidate"]["name"] == "field-tree")
    lines = ["# Pre-snap context: bounded development batch", "",
             (f"Development choice: **{summary['development_winner']}**. "
             "The original deployment portfolio and its examined 2025 benchmark are retained unchanged. "
             "This batch tests whether observed pre-snap formation, normalized personnel and box "
             "density improve the physical outcome kernel; it does not establish new final-test performance."), "",
             "## Data and declared protocol", "",
             (f"Dataset `{summary['dataset_id']}` contains {summary['coverage']['rows']:,} fully covered "
             "run/dropback records from 2020–2024. [Snapshot hashes/provenance](presnap_dataset.json) "
             "include the original outcome table, raw PBP and participation bytes and feature-transform hash. "
             "Fresh 2020–2022 participation downloads have retrieval/hash sidecars; 2023–2024 use the retained snapshots."), "",
             ("Train 2020–2021 → validate 2022; train 2020–2022 → validate 2023; train 2020–2023 → validate 2024. "
             "Each split keeps complete games chronological and identical training/evaluation rows across every ablation. "
             "Leaf counts use training only; physical bins are declared in advance. 2025 is not joined or scored. 2024 and earlier "
             "have informed prior work, so all folds are retrospective development and not untouched holdouts."), "",
             ("13 configurations × 3 folds, one CPU/BLAS thread, seed 42. Candidates are a refit of the original "
             "field-only tree specification, a field-zone baseline, hierarchical backoff tables and shallow "
             "honest trees. No large hyperparameter sweep was launched."), "",
             ("The plan froze before fitting. Selection requires lower pooled joint NLL with nominal paired "
             "game-clustered 95% interval entirely below zero and improvement in at least 2/3 folds; otherwise "
             "the simpler field-only tree remains. These intervals describe paired development scores, "
             "are not adjusted for model selection/multiple comparisons, and do not certify future improvement."), "",
             "| Season | Run/dropback rows | Fully covered | Coverage |", "| --- | ---: | ---: | ---: |"]
    for year, audit in summary["coverage"]["seasons"].items():
        lines.append(f"| {year} | {audit['run_dropback_rows']:,} | {audit['complete_rows']:,} | {audit['complete_fraction']:.1%} |")
    lines += ["", ("Complete-case eligibility is fixed across all feature ablations; results apply to these "
              "covered snaps. Eligibility and missingness are not learned predictors. Special teams and "
              "unattributed penalties are outside this batch, and their existing coverage limitations remain."), "",
              "## Feature semantics and source shift", "",
              ("- Formation: PBP shotgun 0/1, with explicitly charted pistol as category 2. Old EMPTY/SINGLEBACK "
              "labels do not identify QB alignment; the PBP flag is used instead. Source disagreement counts "
              "are retained in the coverage audit. No taxonomy inferred from outcomes."),
              ("- Personnel: RB+FB, TE, WR, OL (C/G/T subtypes merged), and defensive DB (CB/S subtypes merged). "
              "Old grouped strings omit QB and usually OL; infer one QB and the remaining linemen only when "
              "the result is a valid 11-player offense with 5–7 OL. Require 11 defenders and reject unknown, "
              "mixed summary/subtype, special-team or inconsistent tokens. Recorded roster positions "
              "are not a guarantee of actual blocking/coverage alignment."),
              ("- Box count: integer 1–11 at the snap; zero and null are missing. Surplus is box defenders "
              "minus OL+TE, a potential-blocker count, not observed blocking assignments."),
              ("- Explicit interactions: box surplus×heavy personnel (≥2 TE or ≥6 OL), box surplus×compressed "
              "field (≤20 yards), WR−DB count. Hierarchical interaction keys also condition formation, box and heavy personnel "
              "on 20-yard physical zones."),
              ("- 2020–2022 NGS grouped personnel and 2023–2024 FTN roster-position strings have different "
              "measurement conventions. DL versus LB counts are deliberately collapsed to avoid treating "
              "roster-designated edge players as an unchanged alignment definition. 2023 validates across "
              "that source change; even count normalization does not prove provider invariance."),
              ("- Tactical state, team IDs, future state, pressure, realized pass rush, time to throw, routes, "
              "coverage and air yards are excluded. The displayed numbers are observable physical context, "
              "not causal effects of freely choosing an opponent's formation."), "",
              "## Same-play rolling results", "",
              (f"Pooled validation: {summary['validation_plays']:,} snaps across {summary['validation_games']} "
              "games. Lower NLL is better. Each difference is candidate minus the same-play field-tree baseline."), "",
              "| Candidate | Joint NLL | ΔNLL | Game-bootstrap 95% interval | Δ2022 | Δ2023 | Δ2024 |",
              "| --- | ---: | ---: | --- | ---: | ---: | ---: |"]
    for row in summary["results"]:
        ci = row["uncertainty"]["confidence_interval_95"]
        ds = row["fold_nll_differences"]
        lines.append(f"| {row['candidate']['name']} | {row['joint_nll']:.6f} | {row['uncertainty']['point']:+.6f} | "
                     f"[{ci[0]:+.6f},{ci[1]:+.6f}] | {ds[0]:+.5f} | {ds[1]:+.5f} | {ds[2]:+.5f} |")
    lines += ["", ("The field-only tree is the existing `tree-d5-s150` specification refit on the "
              "same covered training rows, with the original fixed outcome support and geometry rules. "
              "The contextual tree selects thresholds on one half of historical games and estimates leaf "
              "counts on the other; counts shrink toward the field-only model. Backoff tables add formation, "
              "personnel and box levels sequentially, each shrunk toward the preceding field/context prediction. "
              "This makes negative results assessable: extra context is neither assumed beneficial nor "
              "silently used to change action frequencies or evaluation coverage."), "",
              "## Per-action and rare-event/tail checks", "",
              "| Candidate | Run ΔNLL | Dropback ΔNLL | Mechanism NLL | Mechanism Brier | Gain-bin RPS |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary["results"]:
        lines.append(f"| {row['candidate']['name']} | {row['per_action_uncertainty']['run']['point']:+.6f} | "
                     f"{row['per_action_uncertainty']['dropback']['point']:+.6f} | {row['event_nll']:.6f} | "
                     f"{row['event_brier']:.6f} | {row['gain_rps']:.6f} |")
    rich = min((r for r in summary["results"] if r["candidate"]["groups"]), key=lambda r: r["joint_nll"])
    lines += ["", (f"Rare-event calibration for the strongest contextual candidate, **{rich['candidate']['name']}**, "
              "versus the field-only tree. These checks do not independently select a model. Physical "
              "gain tails include the target's net return/enforcement displacement, not just offensive "
              "statistical rushing/receiving yards. Intrinsic turnovers include non-scoring interceptions, "
              "lost fumbles and defensive TDs; turnover on downs remains a rule-layer event."), "",
              "| Outcome | Observed | Candidate predicted | Field-tree predicted | ΔBrier 95% interval |",
              "| --- | ---: | ---: | ---: | --- |"]
    for group, values in rich["tails"].items():
        b = baseline["tails"][group]
        ci = values["paired_brier_uncertainty"]["confidence_interval_95"]
        lines.append(f"| {group} | {values['observed_events']} ({values['observed_rate']:.3%}) | "
                     f"{values['predicted_rate']:.3%} | {b['predicted_rate']:.3%} | [{ci[0]:+.7f},{ci[1]:+.7f}] |")
    lines += ["", ("Every fold stores per-action Bernoulli log loss/Brier scores and fixed low-probability "
              "reliability bins for turnovers, TDs, safety, sacks, 20+/40+ net gains and losses. Structural "
              "zero probabilities (sacks on designed runs) are scored correctly rather than clipped. "
              "Bootstrap resamples whole games, 2,000 draws with seed 42; safety/extreme-tail counts are small, "
              "and intervals should not be read as precise future calibration guarantees. Full metrics, "
              "per-action intervals and run/model/source hashes are in [presnap_benchmark.json](presnap_benchmark.json)."), "",
              "## Comparison with the saved incumbent", "",
              (f"The saved original validation portfolio (`{old_run.name}`, trained 2018–2023) scores "
              f"**{metrics['joint_nll']:.6f}** joint NLL on the identical {len(validation):,} covered 2024 snaps. "
              "It is a supplemental retrospective diagnostic, not ranked with the new rolling batch: "
              "it had broader 2018–2023 training and its component selection already used 2024. "
              "The original refit trained through 2024 was not scored on 2024, and no new 2025 evaluation occurred."), "",
              "## Decision and reproducibility", "",
              (f"The declared development rule chooses **{summary['development_winner']}**. "
              "The previously saved deployment portfolio is retained; no richer model automatically replaces it. "
              "A further feature/schema revision would be a new declared development batch, with a genuinely "
              "new external evaluation needed before claiming independent improvement. Timing, complete "
              "penalty hazard/enforcement, defensive-call identification and rare-rule gaps from the [first "
              "benchmark](model_report.md) remain."), "",
              "```sh", "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.context_experiments",
              "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python scripts/explainable/control_presnap.py",
              "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python scripts/explainable/report_presnap.py", "uv run pytest -q",
              "uv run ruff check .", "```", "",
              ("The runner resumes completed exact-dataset/configuration/fold runs after hash verification; "
              "it preserves failures. Its declared plan is `experiments/presnap_plan.json`, and the summary "
              "is `experiments/presnap_summary.json`. Every fit has a source.zip, dataset hashes, feature schema, "
              "configuration, seed, covered row counts, fitted model, proper scores, tail calibration and "
              "inspectable explanations in the existing tracker. Preserve raw data and experiments together. "
              "The versioned manifest contains hashes and provenance, not the source bytes themselves."), ""]
    matched = next(r for r in control["candidates_vs_matched_control"] if r["candidate"] == rich["candidate"]["name"])
    ci = matched["uncertainty"]["confidence_interval_95"]
    matched_lines = ["## Matched estimator control: isolate feature value", "",
        ("After the first fits, three additional field-only fits used the exact contextual-tree "
         "honest game partitions, depth, minimum leaf size and backoff strength. This single declared "
         "control isolates feature value from estimator changes; it is not another parameter search."), "",
        (f"Matched field-only control: **{control['control_nll']:.6f}** pooled joint NLL. "
         f"The strongest contextual tree adds **{matched['uncertainty']['point']:+.6f} nats/play** "
         f"(nominal paired game-bootstrap 95% interval [{ci[0]:+.6f}, {ci[1]:+.6f}]). "
         "This small retrospective feature gain is much smaller than the initial comparison with "
         "the original field-tree specification suggested. It improves all three folds; it is not "
         "independent or causally identified evidence of future improvement."), "",
        "| Candidate | ΔNLL vs matched control | 95% interval | Run ΔNLL | Dropback ΔNLL |",
        "| --- | ---: | --- | ---: | ---: |"]
    for row in control["candidates_vs_matched_control"]:
        if not row["groups"]:
            continue
        interval = row["uncertainty"]["confidence_interval_95"]
        matched_lines.append(f"| {row['candidate']} | {row['uncertainty']['point']:+.6f} | "
                             f"[{interval[0]:+.6f}, {interval[1]:+.6f}] | "
                             f"{row['per_action_uncertainty']['run']['point']:+.6f} | "
                             f"{row['per_action_uncertainty']['dropback']['point']:+.6f} |")
    matched_lines += ["",
        ("Full trees use box count for runs in every fold and TE count for dropbacks in the "
         "2023-validation fold; remaining splits use field position. Explicit interaction columns "
         "are never selected: tree-interactions is prediction-identical to tree-all. Formation adds "
         "little. The broader backoff tables worsen scores in every fold."), "",
        ("Calibration separates the same two effects. Against the original field tree, the new "
         "estimator worsens touchdown and safety Brier scores. Against the matched estimator, "
         "context modestly improves touchdown/sack Brier scores; turnover and 40-yard-tail intervals "
         "include zero. Every matched-control tail interval and actual split feature is retained "
         "in the machine-readable results. These small gains do not justify automatically replacing "
         "the saved deployment portfolio."), ""]
    insertion = lines.index("## Comparison with the saved incumbent")
    lines[insertion:insertion] = matched_lines

    # Fix compact identifier prose without altering numerical data or tables.
    text = "\n".join(lines)
    for token in ["2020", "2021", "2022", "2023", "2024", "2025", "95%", "13", "39"]:
        text = text.replace("through"+token, "through "+token).replace("trained"+token, "trained "+token)
    (docs/"presnap_report.md").write_text(text)
    chart_rows = [r for r in control["candidates_vs_matched_control"] if r["candidate"].startswith("tree-")]
    max_abs = max(abs(r["uncertainty"]["point"]) for r in chart_rows)*1.1 or .01
    rows = ""
    for row in chart_rows:
        d = row["uncertainty"]["point"]
        width = abs(d)/max_abs*49
        left = 50 if d >= 0 else 50-width
        rows += (f'<div class="row"><span>{html.escape(row["candidate"])}</span><div class="axis">'
                 f'<div class="bar" style="left:{left:.3f}%;width:{width:.3f}%;background:var(--chart-{2 if d>=0 else 1})"></div>'
                 f'</div><b>{d:+.4f}</b></div>')
    chart = f'''<!doctype html><html><head><meta charset="utf-8"><style>
body{{margin:0;color:var(--foreground);font-family:var(--font-sans);font-size:13px}}
h2{{font-size:18px;margin:0 0 8px}}p{{color:var(--muted-foreground);line-height:1.5}}
.row{{display:grid;grid-template-columns:190px minmax(50px,1fr) 68px;gap:10px;align-items:center;margin:12px 0}}
.axis{{position:relative;height:16px;background:linear-gradient(to right,transparent 49.8%,var(--border) 49.8%,var(--border) 50.2%,transparent 50.2%)}}
.bar{{position:absolute;height:16px;border-radius:3px}}b{{text-align:right;font-variant-numeric:tabular-nums}}
.box{{background:var(--card);padding:16px;border-radius:var(--radius);margin:20px 0}}
@media(max-width:450px){{.row{{grid-template-columns:136px 1fr 58px;gap:6px;font-size:11px}}}}
</style></head><body><h2>Do pre-snap features improve the kernel?</h2>
<p>Contextual tree minus matched field-only estimator joint NLL. Left of zero improves; right worsens.
Same {summary['validation_plays']:,} covered plays; rolling 2022–2024 development, one CPU thread.</p>{rows}
<div class="box"><strong>Development choice: {html.escape(summary['development_winner'])}</strong>
<p>Original deployment portfolio retained. 2025 was not re-scored.
Feature gains are small; engineered interactions add no measurable value.
The batch includes formation, normalized personnel, box density and explicit interactions.</p></div>
<p>Counts are normalized across NGS/FTN source changes. These are retrospective development results;
no new independent final-test claim. Calibration, per-action scores and game-bootstrap intervals are saved.</p>
</body></html>'''
    (docs/"presnap_benchmark.html").write_text(chart)
    with Run(root, name="presnap-v1/report-integrity-audit", dataset=dataset,
             config={"batch": "presnap-v1", "stage": "artifact_audit", "development_choice": summary["development_winner"]},
             splits=summary["plan"]["splits"], features=["action", "yardline_100"]) as audit:
        for name in ["presnap_benchmark.json", "presnap_dataset.json", "presnap_report.md", "presnap_benchmark.html"]:
            shutil.copyfile(docs/name, audit.path/name)
            audit.artifact(audit.path/name)
        for row in summary["runs"] + [{"run_id": rid} for rid in control["control_runs"]]:
            errors = verify(root, root/ "experiments/explainable"/row["run_id"])
            if errors:
                raise ValueError(f"Fit integrity failure: {errors}")
        if verify(root, diagnostic.path):
            raise ValueError("Diagnostic integrity failure")
        audit.log_metrics({"verified_fits": len(summary["runs"])+len(control["control_runs"]), "extra_2025_predictions": 0})
    print(json.dumps({"report": str(docs/"presnap_report.md"), "development_choice": summary["development_winner"],
                      "best_contextual": rich["candidate"]["name"], "best_context_delta": rich["uncertainty"],
                      "matched_context_delta": matched["uncertainty"], "deployment": "original portfolio retained",
                      "original_same_2024_nll": metrics["joint_nll"], "audit_run": audit.path.name}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    with threadpool_limits(limits=1):
        report(parser.parse_args().root)
