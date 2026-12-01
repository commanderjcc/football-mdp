"""Evidence and unsupported-transition contract; no population penalty hazard invented."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from football_transition.explainable.penalty_contract import PenaltyCoverage, assess_penalty_support
from football_transition.explainable.tracking import Run, digest, verify, write_json


def report(root: Path) -> None:
    root = root.resolve()
    summary = json.loads((root/"experiments/explainable/penalty_summary.json").read_text())
    dataset = json.loads((root/"data/explainable/penalties/manifest.json").read_text())
    counts = summary["audit"]["overall"]
    old = json.loads((root/"experiments/explainable/20261129T031158-9bebaf7a4d/run.json").read_text())
    for name in ["model_report.md", "benchmark.json"]:
        if digest(root/ "docs/explainable"/name) != old["artifacts"][name]["sha256"]:
            raise ValueError(f"Examined benchmark artifact changed: {name}")
    incumbent = json.loads((root/"experiments/explainable/summary.json").read_text())
    if verify(root, root/ "experiments/explainable"/incumbent["holdout_run_id"]):
        raise ValueError("Original deployment artifact changed")
    for run_id in summary["runs"].values():
        if verify(root, root/ "experiments/explainable"/run_id):
            raise ValueError("Penalty evidence artifact changed")
    support = assess_penalty_support(PenaltyCoverage("dataset:"+dataset["dataset_id"]), outcome_event="normal")
    summary["controller_support_on_ordinary_sample"] = support.to_dict()
    summary["interpretation_notes"] = {
        "possibly_live_unknown_only": "hypothetical allocation of326potential ordinary live-nullification records; not sharp bounds",
        "including_no_snap_one_record_one_opportunity": "assumes every eligible unknown-call no-snap record is one ordinary call opportunity; numerator is nullification OR no-snap interruption, not only live nullification",
        "rate_keys": "Legacy run/dropback_nullification_record_fraction keys denote scenario event-record fractions; they are not estimated population hazards",
        "parser_validation": "Deterministic label rules with targeted tests, not independently annotated precision/recall or proof of legal timing",
        "actor": "Clause team tokens often identify team; offensive/defensive role is conditional on observed action/phase",
        "scope": "No full hazard model, predictive calibration or proper-score target fitted; unknowns remain null rather than0"}
    docs = root/ "docs/explainable"
    write_json(docs/"penalty_benchmark.json", summary)
    write_json(docs/"penalty_dataset.json", dataset)
    lines = ["# Nullifying penalties: identification boundary and controller contract", "",
             ("**No defensible full action-conditioned penalty hazard was fitted.** Public play-by-play "
             "supports a useful outcome-label audit and some descriptive played-record fractions, "
             "but not the complete intended-action/exposure denominator needed by the requested MDP. "
             "The saved transition portfolio and examined2025artifacts are unchanged. Unresolved "
             "penalty probability is unknown, not zero."), "",
             (f"The bounded batch scanned **{counts['raw_rows']:,}raw records** from2018–2024 and retained "
             f"all of them in its denominator audit. It found **{counts['candidate_rows']:,}penalty-related "
             f"records**, including **{counts['mention_without_flag_rows']:,}narrative mentions without "
             "a positive structured penalty flag**. Those rows are not silently labeled no-foul or dropped."), "",
             "## What is and is not identified", "",
             ("The source can often identify a team, named foul, listed yards, final clause disposition, "
             "or a narrated broad action on a played/nullified snap. It does not prove the intended "
             "run/pass/kick choice before every whistle, nor enumerate every ready-for-play exposure. "
             "A later selected play is not the previous intended action: a coach may reselect after "
             "a penalty, changed field position or stopped clock."), "",
             ("PBP row counts are not automatically ready-for-play opportunities. Administrative rows "
             "are present; multiple fouls can share a row; dead-ball and live-ball administration can "
             "coexist; corrected descriptions can conflict with a no-snap foul type. A model fit only "
             "where the action survives in the record would condition on an observation mechanism "
             "that depends on the foul and outcome. This batch therefore declines to turn a selected "
             "record cohort into an unbiased run-versus-pass hazard."), "",
             ("The useful output is an exact source/label audit, explicit allocation sensitivity and "
             "a fail-closed coverage interface. No statistical fit, pseudo-ground-truth calibration "
             "or fabricated exposure denominator is supplied. Model, calibration and proper-score "
             "fields are null with an explanation, rather than misleading zero scores."), "",
             "## Source universe and chronological protocol", "",
             ("All2018–2024raw PBP rows are scanned for penalty flag1or narrative penalty/offsetting "
             "mentions. Existing source bytes, URL/retrieval sidecars and hashes are retained. The "
             "prepared first-benchmark outcomes are joined only to audit whether a previously recorded "
             "net endpoint is available; they do not define the penalty candidate universe."), "",
             ("The plan declares historical2018–2021versus audit2022, then advances through2023and2024. "
             "These are source/identification checks, not fitted validation scores or untouched "
             "holdouts. No2025raw-file labels, model fits or predictions were added. One CPU/BLAS "
             "thread, one audit pass, seed42for conditional descriptive game resampling, no hazard "
             "model fits or parameter search. Narrative, foul and post-play fields are outcome-audit "
             "evidence only; they never enter a pre-snap predictor design."), "",
             "| Season | All penalty candidates | Positive flag | Unknown broad action | No-snap evidence | Possibly-live unknown pool |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for year, audit in summary["audit"]["seasons"].items():
        lines.append(f"| {year} | {audit['candidate_rows']:,} | {audit['penalty_flag_rows']:,} | "
                     f"{audit['unknown_action_candidates']:,} | {audit['known_no_snap_candidates']:,} | "
                     f"{audit['potential_unknown_action_pool']:,} |")
    lines += ["", "| Timing evidence category | Records |", "| --- | ---: |"]
    lines += [f"| {name} | {n:,} |" for name, n in counts["timing_counts"].items()]
    lines += ["", ("Timing categories are conservative label-rule evidence, not a verified NFL officiating "
              "classification. Literal live, nullification and post-play flags are also retained so "
              "categories do not erase overlap. A no-play row is not assumed to mean no snap."), "",
              "## Attribution and disposition rules", "",
              ("- Candidate rows include every positive structured flag and every penalty/offsetting "
              "narrative mention. Administrative/deleted/unknown rows remain in the audit universe. "
              "Their eligibility for descriptive record fractions is explicit, not a silent data deletion."),
              ("- Raw broad actions are used where present, with scrambles assigned to dropback and "
              "kneels/spikes/tries kept separate. Otherwise only explicit played pass/sack/scramble, "
              "run-location or kick text before the first foul clause can recover a broad action. "
              "Foul type, shotgun/field-goal formation and the next play do not supply the call. "
              "Conflicting action tokens remain unresolved. These labels recover observable broad "
              "behavior, not a verified intended play design."),
              ("- Apparent no-snap evidence requires no live evidence, no-play coding/text, and an "
              "explicit before-snap phrase or a declared false-start/encroachment/neutral-zone/delay "
              "foul category.63records have contradictory no-snap-type versus live evidence; they "
              "are retained as conflicts outside clean played-record denominators, not forced into "
              "either timing branch."),
              ("- Every `Penalty on` clause is parsed separately for declined, offsetting, explicit "
              "enforcement, single-foul positive-flag acceptance evidence or unresolved disposition. "
              "An enforcement phrase in an offsetting clause does not make it an accepted-yardage "
              "outcome. Mixed accepted/declined and compound offsetting rows stay distinct."),
              ("- Clause team tokens identify named teams. Relative actor/opponent roles are reported "
              "only with identified broad action/phase; kickoff actors are the kicking team. Raw "
              "possession roles remain explicitly nominal for unknown-phase records."),
              ("- Foul names are matched against structured names present in that season; unmatched "
              "names remain missing. A narrative yardage token is a listed quantity, not guaranteed "
              "net enforcement. No regex label is claimed to be an independent precision/recall audit."), "",
              "| Row disposition evidence | Records |", "| --- | ---: |"]
    lines += [f"| {name} | {n:,} |" for name, n in counts["disposition_counts"].items()]
    lines += ["", f"There are{summary['audit']['clauses']:,}parseable foul clauses. Clause dispositions: "
              + ", ".join(f"{key}={value:,}" for key, value in summary["audit"]["clause_status_counts"].items())+".", "",
              "## Component-level support", "",
              "| Component present/recoverable under these rules | Candidate rows |", "| --- | ---: |"]
    labels = {"source_actor_and_field": "Source teams and valid field present (not proof of intended actor/phase)",
              "structured_team": "Structured foul team present", "structured_type": "Structured foul type present",
              "structured_yards": "Structured penalty-yard field present",
              "structured_fields_and_single_clause": "Structured team/type/yards with exactly one parsed clause",
              "all_clause_teams_parsed": "All clause team tokens parsed",
              "all_clause_actor_sides_known": "All relative clause sides resolvable with observed action/phase",
              "multiple_clauses": "Multiple foul clauses",
              "prepared_endpoint_available": "First benchmark has an observed/canonical endpoint label"}
    for key, label in labels.items():
        lines.append(f"| {label} | {counts['identifiability'][key]:,} |")
    lines += ["", (f"Narrative broad actions add{counts['action_basis_counts'].get('explicit_pre_foul_narrative_broad_action',0):,} "
              "candidate labels beyond raw broad-action codes. That useful recovery does not fix "
              "missing intended calls on no-snap events or prove that the remaining missing action "
              "is random. Clause-level type names are recovered for "
              f"{summary['audit']['clause_fields']['type_parsed_against_season_vocabulary']:,}clauses and listed "
              f"yards for{summary['audit']['clause_fields']['listed_yardage_token']:,}; these are not "
              "equivalent to complete, final accepted enforcement."), "",
              ("A net endpoint is only one outcome component. Complete foul timing, all final "
              "dispositions, replay/loss-of-down/automatic-first-down, possession and score changes, "
              "clock runoff/restart and untimed extensions are not encoded by one structured "
              "team/type/yards tuple. The source `first_down_penalty` flag also depends on the line "
              "to gain and must not be mistaken for a context-free automatic-first-down rule."), "",
              "## Denominators and missing-action allocation sensitivity", "",
              ("For known ordinary played-action records, let`N_a`be the retained record count and "
              "`K_a`the record count with live-nullification evidence. Allocating`m_a`unknown records "
              "as extra action-specific events changes **both** numerator and denominator:"), "",
              "```text", "record_fraction_a = (K_a + m_a) / (N_a + m_a)", "```", "",
              ("This is a descriptive record fraction under an allocation rule. The desired "
              "action-conditioned hazard needs true intended-action decision/ready-for-play "
              "opportunities, which are not identified here."), "",
              "| Recovered broad action | Ordinary records N | Live-nullification-evidence records K | K/N (selected records only) |",
              "| --- | ---: | ---: | ---: |"]
    for action, d in counts["ordinary_action_record_counts"].items():
        lines.append(f"| {action} | {d['records']:,} | {d['nullified_records']:,} | {d['nullified_records']/d['records']:.3%} |")
    lines += ["", "Two sensitivity pools answer different questions:", "",
              ("1. **Possibly-live, unknown-action pool:**326records with suitable source team/field, "
              "no clear no-snap evidence, and unresolved ordinary action/timing. Some may actually "
              "be no-snap or special-team events. Allocating them entirely to run or dropback is a "
              "stress assumption, not sharp identification bounds."),
              ("2. **Including no-snap unknown calls:** the first pool plus6,363unknown-call no-snap "
              "records, assuming one ordinary intended-call opportunity per record. The numerator "
              "now means live nullification **or no-snap interruption**, not solely a live foul. "
              "This assumption is intentionally explicit and unverified; some calls could be "
              "kicks, and the source does not enumerate the actual exposure unit. It is not "
              "appropriate to label this result a learned hazard."), "",
              ("The25/50/75%allocations are illustrative, not estimated plausible probabilities. "
              "Fractional allocated records are expected-count arithmetic, not hidden imputation. "
              "Other unresolved/conflicting records remain visible in the audit and are not "
              "silently assigned to this pool. Unknowns therefore do not disappear even where a "
              "given sensitivity calculation has a narrower scope."), ""]
    for pool, rows in summary["sensitivity"]["pools"].items():
        heading = "Including unknown no-snap calls: assumed interruption records" if pool.startswith("including") else "Uncertain possibly-live records only"
        lines += [f"### {heading}", "", "| Scenario | Pool | Run event-record fraction | Dropback event-record fraction | Run−dropback (pp) | Conditional-record95% interval (pp) |",
                  "| --- | ---: | ---: | ---: | ---: | --- |"]
        for row in rows:
            ci = row["conditional_record_bootstrap"]["confidence_interval_95"]
            lines.append(f"| {row['scenario']} | {row['unknown_pool']:,} | {row['run_nullification_record_fraction']:.3%} | "
                         f"{row['dropback_nullification_record_fraction']:.3%} | {row['run_minus_dropback']*100:+.3f} | "
                         f"[{ci[0]*100:+.3f}, {ci[1]*100:+.3f}] |")
        lines += [""]
    lines += [("The small possibly-live pool does not reverse the selected-record ordering. "
              "Adding unknown no-snap calls under the explicit opportunity assumption can reverse "
              "it:75%run allocation makes the run interruption fraction exceed dropback;50%does "
              "not. This demonstrates sensitivity of the proposed full pre-decision interpretation, "
              "not a causal comparison or proof of any allocation. No observed no-snap event is "
              "backfilled from the next chosen play."), "",
              ("Intervals resample complete games,1,000draws, seed42, **conditional on the selected "
              "records and fixed allocation rule**. They are not confidence bounds for an identified "
              "population hazard, do not account for incorrect timing labels or unknown exposure "
              "units, and are not a substitute for missing-action uncertainty. The chronological "
              "2022/2023/2024versions, by-field support and every assumption are retained in "
              "[penalty_benchmark.json](penalty_benchmark.json)."), "",
              "## Controller-visible support contract", "",
              ("The existing kernel is untouched. The new `penalty_contract` module lets a future "
              "controller check **global missing hazard**, even when an individual sampled play "
              "looks ordinary. A sample's `requires_external_rules` flag alone cannot detect "
              "penalty mass that was omitted from the fitted action distribution."), "",
              "```python",
              "from football_transition.explainable.penalty_contract import PenaltyCoverage, assess_penalty_support", "",
              f'coverage = PenaltyCoverage("dataset:{dataset["dataset_id"]}")',
              'status = assess_penalty_support(coverage, outcome_event="normal")',
              'assert status.unresolved_probability is None   # unknown, never assumed zero',
              'assert not status.complete_for_controller',
              'status.require_complete()  # raises UnsupportedTransitionError with specific blocker codes',
              "```", "",
              ("Default blockers are`INTENDED_ACTION_EXPOSURES_UNIDENTIFIED`, "
              "`NO_SNAP_OPPORTUNITY_DENOMINATOR_UNIDENTIFIED`, and "
              "`FULL_NULLIFICATION_HAZARD_NOT_IN_KERNEL`. An observed foul or attached penalty "
              "metadata adds`OUTCOME_PENALTY_ADJUDICATION_REQUIRED`; sample-level unsupported "
              "rules also remain explicit. The future caller must pass actual sample flags and "
              "metadata, not only the event name."), "",
              ("`UnresolvedPenaltyOutcome.from_audit_record` retains source keys, observed broad "
              "action(orNone), timing/disposition evidence and the exact information still needed. "
              "It never fabricates gain, clock, possession or down ruling; `require_resolved()` "
              "raises. `PenaltyAssumptions` records a named missing-action allocation, exposure "
              "rule and external mechanism reference. Merely acknowledging a scenario does not "
              "clear missing-data blockers or implement the mechanism. Future coverage flags are "
              "explicit declarations that must be backed by the caller's referenced evidence; "
              "this repository's current kernel cannot set them true from the audit alone."), "",
              "## Precise additional data and decision", "",
              ("The strongest justified result is the identification boundary and source-linked "
              "outcome evidence, not an unbiased action-conditioned hazard. Before fitting a "
              "controller-ready mechanism, obtain:"), "",
              ("- Intended broad offensive/special-team call immediately before every snap/whistle, "
              "including aborted/no-snap events and ordinary no-foul cases; distinguish a revised "
              "call after a penalty from the previous intent."),
              ("- Ready-for-play/decision exposure records linked to snap/whistle and repeated "
              "dead-ball fouls, with a declared risk unit or duration. Narrative rows alone cannot "
              "verify a one-row/one-opportunity denominator."),
              ("- All foul IDs, teams, live/dead-ball timing, accepted/declined/offsetting decisions "
              "and compound/previous-play links, rather than one flattened foul tuple."),
              ("- Final net field movement, possession, scoring, replay/loss-of-down/automatic "
              "first-down, and clock/runoff/restart/untimed-extension adjudication."),
              ("- Independently checked annotation definitions and missing-label mechanisms. "
              "A future complete-case model needs evidence that its observation restriction "
              "matches the intended transition population, or an explicitly justified sensitivity model."), "",
              ("More complete official gamebook/film annotation can help recover played-foul labels "
              "and dispositions. It cannot reveal an unexecuted intended call without additional "
              "evidence or assumptions. Alternatively, a separately justified exogenous pre-snap "
              "mechanism could be specified with its own opportunity definition; that would be "
              "an explicit model assumption, not a conclusion supplied by this audit."), "",
              ("Retain the current portfolio, keep penalty coverage marked incomplete, and prevent "
              "a controller from treating the missing branch as zero risk. No full officiating "
              "engine, predictive hazard calibration, new2025predictions or deployment replacement "
              "was performed."), "",
              "## Reproduce and preserve", "", "```sh",
              "timeout --signal=INT 600s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.explainable.penalty_experiments",
              "uv run python scripts/explainable/report_penalties.py", "uv run pytest -q", "uv run ruff check .", "```", "",
              (f"Dataset ID:`{dataset['dataset_id']}`. The[snapshot manifest](penalty_dataset.json) "
              "retains exact raw/prepared/derived hashes and source attribution/retrieval URLs. "
              "Plans, source snapshots, outcome-only attribution rules, chronological definitions, "
              "seed, retained candidate/clause tables, unavailable-model reasons, sensitivity "
              "artifacts and example support reports are registered in the existing tracker. "
              "The all-row table is`data/penalties/records.parquet`; foul clauses are "
              "`data/penalties/clauses.parquet`; plan/summary are`experiments/penalty_plan.json`and "
              "`experiments/penalty_summary.json`. Preserve input bytes and experiments together. "
              "The[original benchmark](model_report.md) remains the historical evaluated model, "
              "with its limitations intact."), ""]
    text = "\n".join(lines)
    replacements = {"examined2025artifacts": "examined 2025 artifacts", "}raw": "} raw", "}penalty": "} penalty",
                    "from2018": "from 2018", "All2018": "All 2018", "2024raw": "2024 raw", "flag1or": "flag 1 or",
                    "historical2018": "historical 2018", "2021versus": "2021 versus", "audit2022": "audit 2022",
                    "through2023and2024": "through 2023 and 2024", "No2025raw": "No 2025 raw", "seed42for": "seed 42 for",
                    "category.63records": "category. 63 records", "let`N_a`be": "let `N_a` be", "`K_a`the": "`K_a` the",
                    "Allocating`m_a`unknown": "Allocating `m_a` unknown", "pool:**326records": "pool:** 326 records",
                    "plus6,363unknown": "plus 6,363 unknown", "The25/50/75%allocations": "The 25/50/75% allocations",
                    "Conditional-record95%": "Conditional-record 95%", "it:75%run": "it: 75% run", ";50%does": "; 50% does",
                    "games,1,000draws": "games, 1,000 draws", "seed42,": "seed 42,", "2022/2023/2024versions": "2022/2023/2024 versions",
                    "are`INTENDED": "are `INTENDED", "adds`OUTCOME": "adds `OUTCOME", "action(orNone)": "action (or None)",
                    "new2025predictions": "new 2025 predictions", "ID:`": "ID: `", "The[snapshot": "The [snapshot",
                    "is`data": "is `data", "are`experiments": "are `experiments", "json`and": "json` and", "The[original": "The [original"}
    for a, b in replacements.items():
        text = text.replace(a, b)
    # Keep values separated from prose without changing identifiers or table data.
    import re
    text = re.sub(r"(add|are|for|There are)(\d)", r"\1 \2", text)
    text = re.sub(r"(\d)(raw records|penalty-related|narrative|parseable|clauses)", r"\1 \2", text)
    (docs/"penalty_report.md").write_text(text)
    # Allocation sensitivity visualization. These lines are scenarios, not fitted
    # probabilities or confidence bounds. Plot separate pools/estimands explicitly.
    scenarios = summary["sensitivity"]["pools"]
    curves = []
    for key, label, color in [("possibly_live_unknown_only", "Uncertain possibly-live records", "--chart-1"),
                              ("including_no_snap_one_record_one_opportunity", "Plus no-snap records: assumed opportunities", "--chart-2")]:
        points = sorted([(r["assumed_pool_run_fraction"], r["run_minus_dropback"]*100) for r in scenarios[key]
                         if r["scenario"] in {"all_pool_assumed_run_nullifications", "pool75percent_run", "pool50percent_run",
                                              "pool25percent_run", "all_pool_assumed_dropback_nullifications"}])
        curves.append((label, color, points))
    ymin, ymax = -8, 5
    def xy(x, y):
        return 55+x*570, 235-(y-ymin)/(ymax-ymin)*205
    svg = '<svg viewBox="0 0 660 280" width="100%" height="280" role="img" aria-label="Allocation stress scenarios">'
    for tick in [-6, -3, 0, 3]:
        _, y = xy(0, tick)
        svg += f'<line x1="55" y1="{y:.2f}" x2="625" y2="{y:.2f}" stroke="var(--border)" stroke-dasharray="{4 if tick == 0 else 1}"/>'
        svg += f'<text x="45" y="{y+4:.2f}" text-anchor="end" fill="var(--muted-foreground)" font-size="11">{tick:+d} pp</text>'
    for x in [0, .25, .5, .75, 1]:
        px, _ = xy(x, 0)
        svg += f'<text x="{px:.2f}" y="255" text-anchor="middle" fill="var(--muted-foreground)" font-size="11">{x:.0%}</text>'
    for _, color, points in curves:
        path = " ".join(f"{xy(x,y)[0]:.2f},{xy(x,y)[1]:.2f}" for x,y in points)
        svg += f'<polyline points="{path}" fill="none" stroke="var({color})" stroke-width="3"/>'
        for x,y in points:
            px, py = xy(x,y)
            svg += f'<circle cx="{px:.2f}" cy="{py:.2f}" r="4" fill="var({color})"/>'
    svg += '</svg>'
    chart = f'''<!doctype html><html><head><meta charset="utf-8"><style>
body{{margin:0;color:var(--foreground);font:13px var(--font-sans)}}h2{{font-size:18px;margin:0 0 8px}}
p{{line-height:1.5;color:var(--muted-foreground)}}.legend{{display:flex;gap:16px;flex-wrap:wrap;font-size:12px}}
.legend span::before{{content:"";display:inline-block;width:18px;height:3px;margin:0 6px 3px 0;background:var(--chart-1)}}
.legend span:last-child::before{{background:var(--chart-2)}}.box{{background:var(--card);padding:16px;border-radius:var(--radius);margin:18px 0}}
</style></head><body><h2>Penalty identification: missing calls change the question</h2>
<p>Vertical: run minus dropback event-record fraction (percentage points).
Horizontal: assumed share of unknown records allocated to run. These are assumption stress scenarios, not fitted hazards or confidence bounds.</p>
<div class="legend"><span>Uncertain possibly-live records</span><span>Plus no-snap records: assumed opportunities</span></div>{svg}
<div class="box"><strong>Current kernel: penalty coverage remains incomplete</strong><p>326 uncertain possibly-live records do not reverse the selected-record ordering.
Adding 6,363 unknown-call no-snap records under one-record/one-opportunity assumptions can reverse it.
Intended calls and actual ready-for-play denominators are not identified.</p></div>
<p>No invented hazard probabilities. A new support guard flags missing global hazard even for an ordinary sampled outcome.
The saved portfolio and examined 2025 artifacts are unchanged.</p></body></html>'''
    (docs/"penalty_benchmark.html").write_text(chart)
    with Run(root, name="nullifying-penalty-identification-v1/report-integrity-audit", dataset=dataset,
             config={"batch": summary["batch"], "decision": summary["decision"], "hazard_model_fitted": False},
             splits={"folds": summary["plan"]["folds"], "role": "source/identification audit, not predictive validation"},
             features=[]) as audit:
        for filename in ["penalty_report.md", "penalty_benchmark.json", "penalty_dataset.json", "penalty_benchmark.html"]:
            shutil.copyfile(docs/filename, audit.path/filename)
            audit.artifact(audit.path/filename)
        audit.log_metrics({"source_rows_audited": counts["raw_rows"], "penalty_candidates": counts["candidate_rows"],
                           "hazard_model_fits": 0, "new_2025_predictions": 0,
                           "ordinary_outcome_supported_as_complete": support.complete_for_controller})
    print(json.dumps({"report": str(docs/"penalty_report.md"), "audit_run": audit.path.name,
                      "decision": summary["decision"], "candidate_rows": counts["candidate_rows"],
                      "controller_blockers": support.blockers}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    report(parser.parse_args().root)
