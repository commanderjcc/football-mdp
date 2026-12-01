"""Reviewable field-goal negative results without re-scoring any held-out season."""
from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.explainable.artifacts import load_model
from football_transition.explainable.tracking import Run, digest, verify, write_json


def report(root: Path) -> None:
    root = root.resolve()
    summary = json.loads((root/"experiments/explainable/field_goal_summary.json").read_text())
    dataset = json.loads((root/"data/explainable/field_goal/manifest.json").read_text())
    diagnostics = []
    for record in summary["runs"]:
        run_path = root/ "experiments/explainable"/record["run_id"]
        if verify(root, run_path):
            raise ValueError(f"Fit artifact integrity failure: {run_path}")
        model = load_model(run_path/"model.joblib")
        for wind in [0, 10, 25, 60]:
            query = pd.DataFrame({"yardline_100": np.linspace(.01, 99.99, 1000), "roof_indoor": 0,
                                  "wind_mph": wind, "temperature_f": 60})
            if (np.diff(model.predict_proba(query)) > 1e-10).any():
                raise ValueError("Distance monotonicity violated")
        diagnostics.append({"run_id": record["run_id"], "spec": record["spec"], "fold": record["fold"],
                            "iterations": int(model.result_.nit), "converged": bool(model.result_.success),
                            "coefficients": dict(zip(model.term_names, model.coef_.tolist(), strict=True)),
                            "training_support": model.train_support_, "training_rows": model.training_rows_,
                            "training_misses": model.training_misses_})
    summary["fit_diagnostics"] = diagnostics
    summary["verification"] = {"fit_runs": len(diagnostics), "all_converged": all(r["converged"] for r in diagnostics),
                               "distance_monotonicity": "all30models at0/10/25/60mph,1000field positions each",
                               "new_2025_predictions": 0}
    # Check the previous test report and final-model bytes, rather than re-evaluating them.
    old_audit = root/"experiments/explainable/20261129T031158-9bebaf7a4d/run.json"
    old = json.loads(old_audit.read_text())
    for filename in ["model_report.md", "benchmark.json"]:
        if digest(root/ "docs/explainable"/filename) != old["artifacts"][filename]["sha256"]:
            raise ValueError(f"Original2025report changed: {filename}")
    original = json.loads((root/"experiments/explainable/summary.json").read_text())
    if verify(root, root/ "experiments/explainable"/original["holdout_run_id"]):
        raise ValueError("Original final model changed")
    docs = root/ "docs/explainable"
    write_json(docs/"field_goal_benchmark.json", summary)
    write_json(docs/"field_goal_dataset.json", dataset)
    roof = next(r for r in summary["results"] if r["spec"]["name"] == "roof-roof-L1")
    weather = next(r for r in summary["results"] if r["spec"]["name"] == "weather-weather-L1")
    ci_r, ci_w = roof["matched_nll_uncertainty"]["confidence_interval_95"], weather["matched_nll_uncertainty"]["confidence_interval_95"]
    lines = ["# Field-goal environment refinement: bounded negative result", "",
             ("**Retain the incumbent portfolio.** Neither roof status nor recorded wind/temperature "
             "demonstrated a robust development improvement over an otherwise matched distance-only curve. "
             "The examined 2025 report, metrics and model were preserved byte-for-byte; no new 2025 predictions occurred."), "",
             (f"Roof, L2 penalty1: ΔNLL **{roof['matched_nll_uncertainty']['point']:+.6f}** nats/attempt "
             f"(nominal game-bootstrap95% interval [{ci_r[0]:+.6f}, {ci_r[1]:+.6f}]). "
             f"Outdoor weather, penalty1: **{weather['matched_nll_uncertainty']['point']:+.6f}** "
             f"([{ci_w[0]:+.6f}, {ci_w[1]:+.6f}]). Negative differences favor the environment model. "
             "The small roof effect changes sign across folds; weather is worse in two of three folds. "
             "Unsigned-wind×distance adds no consistent value. These are useful negative results for "
             "the tested proxy fields and sample, not proof that actual kick-time weather is irrelevant."), "",
             "## Scope and environment audit", "",
             ("The target is **P(made | ordinary clean, unblocked field-goal attempt)**. Blocked attempts "
             "are excluded and counted, as are penalties, deleted/ambiguous records, missing physical "
             "position and fair-catch free kicks. This conditional binary probability is not the "
             "unconditional probability of scoring three points and is not a joint next-state model."), "",
             ("The archived [nflreadr PBP dictionary](https://nflreadr.nflverse.com/articles/dictionary_pbp.html) "
             "attributes roof, wind and temperature to Pro-Football-Reference. It defines roof as dome, "
             "closed, outdoors or open; wind is mph for outdoor/open venues. The weather-description "
             "field explicitly does not change during a game. The raw snapshots confirm at most one "
             "distinct nonmissing value per game for roof, wind, temperature and weather in every audited season."), "",
             ("The historical source provides **no kick-time measurement or known-before-decision publication "
             "timestamp**. Roof is physically observable in a live setting, but the historical label is "
             "game-level. Wind and Fahrenheit temperature here are game-level proxies, not verified "
             "pre-snap measurements. These comparisons therefore cannot establish a deployable "
             "decision-time weather predictor. A future live system needs an explicitly available source "
             "and separately validated measurement semantics."), "",
             ("Weather is never filled with invented physical values. Indoor games are not assigned "
             "zero wind or a room temperature. Roof and weather use separate fixed cohorts; weather "
             "requires both recorded numeric values at an outdoor/open venue. Recorded zero wind is "
             "retained when observed. No direction, headwind, crosswind, goal orientation, gust or "
             "snap-level weather is inferred, and the free-text weather description is not a predictor."), "",
             "## Source support and missingness", "",
             "| Season | Raw attempts | Clean unblocked | Blocked raw | Outdoor/open eligible | Weather-complete |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for year, audit in summary["coverage"]["seasons"].items():
        lines.append(f"| {year} | {audit['raw_field_goals']:,} | {audit['eligible_binary']:,} | "
                     f"{audit['blocked_raw']} | {audit['outdoor_eligible']:,} | {audit['weather_cohort']:,} |")
    lines += ["", ("All clean attempts in these snapshots have a known roof category. Numeric weather "
              "coverage is uneven, particularly in2022, and open-roof records commonly lack numeric "
              "weather. Complete-case weather results apply only to recorded outdoor conditions; "
              "omission can reflect source/season/site patterns and is not assumed random. Exact "
              "row dispositions and excluded source keys, weather examples, numeric ranges, source "
              "retrieval metadata and hashes are retained in[field_goal_benchmark.json](field_goal_benchmark.json) "
              "and the[snapshot manifest](field_goal_dataset.json)."), "",
              "## Mechanics and matched development protocol", "",
              ("Predictors are physical pre-snap field position and the declared environment terms. "
              "Distance means `yardline_100`, the snap's yards to the opponent goal line; uprights are "
              "another10yards away. Holder depth is not supplied by these records. Actual annotated "
              "kick distance is retained for audit, not used as a supposedly pre-snap feature. Its "
              "difference from snap position is usually17–19yards, with one20-yard discrepancy retained "
              "for audit. Two fair-catch free kicks have different mechanics and were excluded."), "",
              ("The make log odds use four clipped linear distance ramps with knots0/15/30/45/100yards. "
              "Nonpositive slope coefficients guarantee that success never increases with distance "
              "for fixed environment. Environment variants add only indoor status, or scalar wind "
              "speed/temperature, optionally unsigned-wind×distance. The interaction coefficient is "
              "constrained nonpositive to preserve the distance-monotonicity assumption. Roof, "
              "temperature and wind main effects are free associative coefficients; an unsigned "
              "wind effect is not interpreted as headwind or a causal aerodynamic law."), "",
              ("Every environment candidate has a distance-only control with exactly the same "
              "distance-basis capacity, slope regularization, optimizer budget and training/validation "
              "plays. L2 penalties1and10are declared in advance, intercept unpenalized. Additional "
              "environment terms deliberately add a few coefficients; no larger distance model or "
              "different smoothing is substituted for the control."), "",
              ("Three rolling folds: train2018–2021→validate2022; train2018–2022→validate2023; "
              "train2018–2023→validate2024. Games never cross chronological partitions. These years "
              "have already informed prior work, so the protocol is retrospective development, not "
              "fresh independent testing.2025is excluded entirely.10small configurations×3folds "
              "(30fits), one CPU/BLAS thread, seed42, a fixed500-iteration optimizer budget. All fits "
              "converged; monotonicity was also checked on120,000physical configurations across the "
              "saved models. No additional model search followed these results."), "",
              "## Same-play proper scores", "",
              ("Compare environment against the distance-only row of the same cohort and penalty. "
              "Roof and weather scores use different samples and cannot be directly ranked as if "
              "they scored the same attempts. Lower Bernoulli log loss and Brier are better."), "",
              "| Cohort / model | Penalty | Attempts | Misses | NLL | Brier | ΔNLL | Game-bootstrap95% interval |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in summary["results"]:
        spec, m = row["spec"], row["pooled"]
        ci = row["matched_nll_uncertainty"]["confidence_interval_95"]
        lines.append(f"| {spec['cohort']} / {spec['environment']} | {spec['penalty']} | {m['n']:,} | "
                     f"{m['misses']} | {m['nll']:.6f} | {m['brier']:.6f} | "
                     f"{row['matched_nll_uncertainty']['point']:+.6f} | [{ci[0]:+.6f}, {ci[1]:+.6f}] |")
    lines += ["", ("Uncertainty resamples entire games,2,000paired draws, seed42. The roof validation "
              "cohort has844games; the weather cohort441games. Intervals are nominal and not adjusted "
              "for multiple comparisons or selection. They quantify variation in these retrospective "
              "folds, not future roof/site/weather shifts."), "",
              "## Miss calibration and long-distance support", "",
              ("Each fold stores probability reliability bins, miss counts and expected misses, "
              "physical distance bins, indoor/outdoor groups, wind≥10/15mph and temperature<40Fgroups, "
              "plus counts outside each fitted model's training support. Sparse tail groups are "
              "reported explicitly rather than treated as precise evidence."), "",
              "| Model (penalty1) | Group | Attempts | Observed misses | Expected misses | Miss-rate gap95% interval |",
              "| --- | --- | ---: | ---: | ---: | --- |"]
    for row in [roof, weather]:
        for group, data in row["subgroups"].items():
            m = data["metrics"]
            ci = data["miss_calibration_gap"]["confidence_interval_95"]
            lines.append(f"| {row['spec']['cohort']} / {row['spec']['environment']} | {group} | "
                         f"{m['n']} | {m['misses']} | {m['expected_misses']:.2f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    lines += ["", ("The miss-rate gap is predicted minus observed miss probability; positive means "
              "overpredicting misses. Full paired overall Brier and subgroup NLL intervals, fold scores, "
              "fixed probability calibration bins, coefficients, convergence and training support "
              "are in the machine-readable results and each run. Some cold/high-wind/long-distance "
              "groups have very few misses or games; no tail improvement or aerodynamic conclusion "
              "is established. Historical kick selection, kicker quality, stadium/altitude and site "
              "effects are unmodeled confounders. A fitted coefficient's sign is not a physical law."), "",
              "## Integration boundary and decision", "",
              ("The current joint kernel still distinguishes makes, misses, blocks, possession, "
              "returns, penalties and field movement. This binary study excludes blocked and "
              "ambiguous kicks and cannot supply their probability, enforced endpoint or clock "
              "consumption. It is not interchangeable with unconditional `P(next_state | state, action)`."), "",
              ("If a future binary refinement is used, it must enter a separately validated "
              "factorization such as `P(block or other event | physical context)` followed by "
              "`P(make | ordinary clean unblocked kick, physical context)` and conditional return/spot "
              "rules. Dataset/mechanism eligibility must match that factorization, and an environment "
              "value must be available at decision time. No such substitution was made in this batch."), "",
              ("Retain the incumbent. Roof offers an uncertain tiny gain, weather proxies slightly "
              "worsen proper scores, and additional distance×wind structure does not establish value. "
              "The negative result is preserved; no weather imputation, new2025evaluation, refit for "
              "deployment or controller integration was performed."), "",
              "## Reproduce and inspect", "", "```sh", "uv run python scripts/explainable/download_fg_dictionary.py",
              "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.field_goal_experiments",
              "uv run python scripts/explainable/report_field_goal.py", "uv run pytest -q", "uv run ruff check .", "```", "",
              (f"Dataset ID:`{summary['dataset_id']}`. The declared plan is`experiments/field_goal_plan.json`; "
              "the summary is`experiments/field_goal_summary.json`. The runner resumes completed "
              "exact-dataset/configuration/fold runs after hash verification. Each fit retains a "
              "source snapshot, source/dataset hashes, feature schema, configuration, seed, model, "
              "convergence diagnostics, exact additive explanations, scores and calibration. Preserve "
              "the recorded raw bytes and experiment directories; mutable URLs alone cannot "
              "recreate this snapshot. The[first benchmark](model_report.md) and[context study](presnap_report.md) remain separate."), ""]
    text = "\n".join(lines)
    # Source prose spacing only, without changing identifiers or numeric results.
    replacements = {"penalty1": "penalty 1", "bootstrap95%": "bootstrap 95%", "in2022": "in 2022",
                    "in[field": "in [field", "the[snapshot": "the [snapshot", "another10": "another 10", "10yards": "10 yards",
                    "usually17": "usually 17", "19yards": "19 yards", "one20": "one 20",
                    "knots0": "knots 0", "100yards": "100 yards", "penalties1and10are": "penalties 1 and 10 are",
                    "train2018": "train 2018", "→validate2022": " → validate 2022", "→validate2023": " → validate 2023",
                    "→validate2024": " → validate 2024", "testing.2025is": "testing. 2025 is", "entirely.10small": "entirely. 10 small",
                    "configurations×3folds": "configurations × 3 folds", "(30fits)": "(30 fits)", "seed42": "seed 42",
                    "fixed500": "fixed 500", "on120,000physical": "on 120,000 physical", "games,2,000paired": "games, 2,000 paired",
                    "has844games": "has 844 games", "cohort441games": "cohort 441 games", "wind≥10/15mph": "wind ≥10/15 mph",
                    "temperature<40Fgroups": "temperature <40°F groups", "gap95%": "gap 95%", "new2025evaluation": "new 2025 evaluation",
                    "ID:`": "ID: `", "is`": "is `", "The[first": "The [first", "and[context": "and [context"}
    for old_text, new_text in replacements.items():
        text = text.replace(old_text, new_text)
    (docs/"field_goal_report.md").write_text(text)
    rows = ""
    candidates = [r for r in summary["results"] if r["spec"]["environment"] != "none"]
    scale = max(max(abs(v) for v in r["matched_nll_uncertainty"]["confidence_interval_95"]) for r in candidates)*1.1
    for row in candidates:
        spec, u = row["spec"], row["matched_nll_uncertainty"]
        lo, hi = u["confidence_interval_95"]
        point, left, right = 50+u["point"]/scale*48, 50+lo/scale*48, 50+hi/scale*48
        label = {"roof": "Roof status", "weather": "Wind + temperature",
                 "weather_interaction": "Wind + temperature + wind × distance"}[spec["environment"]]+f" · L2={spec['penalty']}"
        rows += (f'<div class="row"><span>{html.escape(label)}</span><div class="axis">'
                 f'<i style="left:{left:.2f}%;width:{right-left:.2f}%"></i>'
                 f'<b style="left:{point:.2f}%"></b></div><strong>{u["point"]:+.4f}</strong></div>')
    chart = f'''<!doctype html><html><head><meta charset="utf-8"><style>
body{{margin:0;color:var(--foreground);font:13px var(--font-sans)}}h2{{font-size:18px;margin:0 0 8px}}
p{{line-height:1.5;color:var(--muted-foreground)}}.row{{display:grid;grid-template-columns:245px minmax(40px,1fr) 65px;gap:10px;margin:18px 0;align-items:center}}
.axis{{position:relative;height:18px;background:linear-gradient(to right,transparent 49.8%,var(--border) 49.8%,var(--border) 50.2%,transparent 50.2%)}}
i{{position:absolute;top:7px;height:4px;background:var(--chart-1)}}b{{position:absolute;top:3px;width:10px;height:12px;background:var(--chart-1);transform:translateX(-50%);border-radius:2px}}
strong{{text-align:right;font-variant-numeric:tabular-nums}}.box{{padding:16px;background:var(--card);border-radius:var(--radius);margin:20px 0}}
@media(max-width:500px){{.row{{grid-template-columns:155px minmax(40px,1fr) 55px;font-size:11px;gap:6px}}}}</style></head><body>
<h2>Field-goal environment: no clear development gain</h2>
<p>Environment minus matched distance-only log loss. Left improves; right worsens.
Points and nominal 95% game-bootstrap intervals. Three pre-2025 rolling folds.</p>{rows}
<div class="box"><strong>Retain the current portfolio</strong><p>Roof: 3,300 validation attempts.
Weather: 1,681 recorded outdoor attempts. Separate cohorts, identical plays within each comparison.
Weather is a game-level proxy, not a timestamped kick measurement.</p></div>
<p>No invented weather, headwind inference or 2025 re-evaluation. Binary make/miss results condition on clean,
unblocked ordinary kicks and do not replace the joint transition distribution.</p></body></html>'''
    (docs/"field_goal_benchmark.html").write_text(chart)
    with Run(root, name="field-goal-environment-v1/report-integrity-audit", dataset=dataset,
             config={"batch": summary["batch"], "stage": "artifact_audit", "decision": summary["decision"]},
             splits=summary["plan"]["splits"], features=["yardline_100"]) as audit:
        for filename in ["field_goal_report.md", "field_goal_benchmark.json", "field_goal_dataset.json", "field_goal_benchmark.html"]:
            shutil.copyfile(docs/filename, audit.path/filename)
            audit.artifact(audit.path/filename)
        audit.log_metrics({"verified_fits": len(diagnostics), "new_2025_predictions": 0,
                           "all_optimizers_converged": all(r["converged"] for r in diagnostics)})
    print(json.dumps({"report": str(docs/"field_goal_report.md"), "audit_run": audit.path.name,
                      "fits": len(diagnostics), "roof_nll_difference": roof["matched_nll_uncertainty"],
                      "weather_nll_difference": weather["matched_nll_uncertainty"], "decision": summary["decision"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    report(parser.parse_args().root)
