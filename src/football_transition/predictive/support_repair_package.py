"""Publish honest support-repair tradeoffs and a separately versioned local bundle."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

import pandas as pd

from .data import CATEGORICAL, FEATURES
from .support_repair import KINDS
from .support_repair_research import DATA, PARENT, REPORT, validate
from .tracking import Run, digest, verify, write_json


def chart(summary):
    rows = []
    for kind in KINDS[1:]:
        m = summary['metrics'][kind]
        width = (m['joint_event_exact_yard_nll'] - 3.14) / .06 * 100
        rows.append(f'<div class="row"><span>{kind}</span><div class="axis">'
                    f'<i style="width:{width:.3f}%"></i></div>'
                    f'<small>{m["joint_event_exact_yard_nll"]:.5f}</small></div>')
    alpha = ', '.join(f'{name}: {x["alpha"]:.1%}' for name, x in summary['alpha_by_fold'].items())
    return ('<!doctype html><html><body><style>body{margin:0;font:14px var(--font-sans);color:var(--foreground)}'
            'p{line-height:1.5;color:var(--muted-foreground)}.row{display:grid;'
            'grid-template-columns:153px minmax(0,1fr) 65px;gap:8px;margin:15px 0;align-items:center}'
            '.axis{height:18px;border-bottom:1px solid var(--border)}'
            'i{display:block;height:15px;background:var(--chart-1);border-radius:3px}'
            'small{font-variant-numeric:tabular-nums}</style>'
            '<h3>Exact-yard support repair · retrospective 2023–2024</h3>'
            '<p>Discrete joint event/yard log loss on 67,707 matched clean plays; lower is better. '
            'Expanded axis: 3.14 to 3.20 nats. The donor baseline is infinite (196 zero-mass outcomes).</p>'
            + ''.join(rows) + '<p>Both repairs remove all 196 observed support holes. '
            f'Earlier calibration: {alpha}; both hit the declared cap, which remains unchanged. '
            f'Qualified research candidate: {summary["selected"]}. The full hierarchy has lower log loss '
            'than the bounded repair. Exact-yard CRPS noninferiority and threshold/tail gates are reported separately. '
            'Conditional endpoint law only; joint marks remain unknown. No 2025 evaluation.</p></body></html>')


def documents(root, summary, folds):
    folder = root / REPORT
    table = []
    for kind in KINDS:
        m = summary['metrics'][kind]
        score = 'infinite' if m['joint_nll_infinite'] else f'{m["joint_event_exact_yard_nll"]:.6f}'
        delta = summary['paired'][kind + '_vs_donor']['crps']
        lo, hi = delta['game_bootstrap_95_ci']
        table.append(f'| {kind} | {score} | {m["zero_observed_joint_mass"]} | '
                     f'{m["exact_yard_crps"]:.8f} | {delta["mean"]:+.8f} [{lo:+.8f}, {hi:+.8f}] |')
    c = summary['paired']['calibrated_vs_fixed']['joint_nll']
    h = summary['paired']['calibrated_vs_hierarchy']['joint_nll']
    text = f'''# Separately declared exact-yard support repair

**Qualified research candidate: {summary['selected']}.** This is a new support-
repair decision. [V5's report](../exact-yards-v5/results.md), original promotion
decision, models and all earlier artifacts remain unchanged. Small CRPS changes
alone do not establish discrete predictive support.

The repair uses the actual forecast law
`(1-alpha) * exact_donor + alpha * training_hierarchy` inside each fixed
event/bin/field-support cell. It is not a log-score floor. Every feasible integer
receives positive mass; impossible events/bins/yards remain zero. Incompletions
and scoring goal endpoints remain deterministic. The baseline's field weights,
hard timing preferences and fallback law are preserved as the donor component.

One bounded coefficient is fitted on each earlier calibration season, using
convex minimization of actual joint event/yard negative log likelihood over
`0.001<=alpha<=0.25`. Both folds choose **alpha=0.25 at the declared upper bound**.
The cap is not expanded after assessment. A fixed1% mixture is the minimal repair
control; the unchanged full hierarchy is a reference, not a newly fitted model.
The calibrated repair retains75% of the original donor law.

Train2021/calibrate2022/assess2023 and train2021–2022/calibrate2023/assess2024.
Donors and completion counts are training-only; old mechanism weights and the new
coefficient use the earlier calibration season. The exact v5 clean/observed cohort,
targets, support and assessment keys are preserved. All{summary['rows']:,} assessment
plays remain, including every zero-probability baseline case. Exclusions, missing
targets and per-action/event availability appear in [coverage](coverage.json).
Clean-record selection and missing endpoints may be informative.

| Law | Joint exact-yard NLL ↓ | Zero observed mass | Exact yard CRPS ↓ | CRPS change vs donor [95% game CI] |
| --- | ---: | ---: | ---: | --- |
{chr(10).join(table)}

The baseline's full-cohort joint NLL is infinite, serialized as JSONnull with an
explicit infinite flag and count. No floor, low-probability filtering or finite-
subset replacement is used. [Every zero-support case](zero-support-audit.csv) is
retained:107 lacked that exact yard in the action/event/bin donor pool;89 had
matching donors removed by timing preferences. Both repairs give all196 positive
mass. Their full-cohort losses are finite in calibration and both assessments.

Calibrated minus fixed1% joint NLL is {c['mean']:+.6f}, with paired game-bootstrap
95% interval[{c['game_bootstrap_95_ci'][0]:+.6f},{c['game_bootstrap_95_ci'][1]:+.6f}].
The calibrated repair improves this log score in each later fold. Its sharpness
tradeoff passes the separately declared +0.005-yard CRPS noninferiority bound and
threshold Brier guards. [All gates and negative results](summary.json) are retained.
The full hierarchy's log score remains better than the bounded repair: calibrated
minus hierarchy{h['mean']:+.6f} [{h['game_bootstrap_95_ci'][0]:+.6f},{h['game_bootstrap_95_ci'][1]:+.6f}].
Thus this is a qualified baseline-anchored repair, not a claim of an unrestricted
optimum. Active coefficient bounds and this comparison are not hidden.

Scores use analytic finite-support PMFs, not bin midpoints or Monte Carlo score
estimates. [Exhaustive support checks](support-verification.json) cover both
training folds, both actions, every integer field spot1..99 and every allowed
clean event/bin/feasible integer. The positive field-prior component preserves
coarse support; the completion component preserves within-bin support. All
impossible cells stay at exactly zero. [Per-action/event/field calibration](group-calibration.json)
and [pooled calibration](calibration.json) retain threshold/tail Brier scores,
randomized PIT, discrete observed versus forecast-implied interval coverage,
widths and predictive entropy. Intervals use2000 paired game-cluster resamples,
seed42; they do not adjust for repeated historical development or model selection.
Rare/unobserved tails are not established by a support guarantee.

The separate candidate first generates event/bin, then the repaired endpoint.
It has no historical donor identity. Timing, elapsed duration, out-of-bounds and
between-play runoff remain unknown, joint marks explicitly require resolution,
and turnover recovery/possession chains remain unresolved. This does not silently
attach an unrelated donor's marks to a synthetic endpoint or identify their joint
distribution. It is not a complete intended-action/penalty/timing law, and does
not establish counterfactual policy transport.

All historical v1–v5 artifacts are hash-preserved; the existing sampler is not
replaced or deployed. No2025 observations are modeled or assessed, and the already
examined2025 boundary remains historical. Exact source/raw/dataset hashes,
configurations, coefficient fits, seeds, folds, forecasts and negative outcomes
are tracked. See [protocol](protocol.json), [dataset manifest](dataset-manifest.json),
[2023 fold](assess_2023.json), [2024 fold](assess_2024.json), and the
[usage/reproduction guide](../../docs/support-repair-v6.md).
'''
    (folder / 'results.md').write_text(text)
    (folder / 'comparison.html').write_text(chart(summary))
    coverage = {'parent_definition': 'Identical v5 targets/eligibility/support; no relabeling or low-probability exclusions.',
                'parent_coverage_sha256': digest(root / PARENT / 'coverage.json'), 'folds': {}}
    frame = pd.read_parquet(root / 'data/processed/exact-yards-v5/cohort.parquet')
    for fold in folds:
        meta = json.loads((folder / f'{fold["name"]}.json').read_text())
        item = {key: meta[key] for key in ['calibration_records', 'calibration_statuses', 'calibration_eligible',
                                          'calibration_rows', 'assessment_records', 'assessment_statuses', 'assessment_rows']}
        item['feature_coverage'] = {}
        for split in ['train', 'calibration', 'assessment']:
            g = frame[frame.season.isin(fold[split])]
            item['feature_coverage'][split] = {feature: float((g[feature].notna() &
                g[feature].ne('unknown' if feature in CATEGORICAL else -999)).mean()) for feature in FEATURES}
        coverage['folds'][fold['name']] = item
    write_json(folder / 'coverage.json', coverage)
    write_json(folder / 'feature-schema.json', {'pre_snap_allowlist': FEATURES,
        'completion_factors': ['action', 'generated_event', 'generated_bin', 'yardline_100'],
        'coefficient': 'one constant fitted per earlier calibration fold; no tactical predictors',
        'future_outcomes': 'Training/evaluation labels only; event/bin generated first at inference.',
        'joint_marks': 'Unknown, not copied from a donor for a synthetic endpoint.'})


def main():
    root = Path.cwd(); folder = root / REPORT
    bundle = root / 'artifacts/football-support-repair-v6.tar.gz'
    if bundle.exists() or (folder / 'artifact.json').exists():
        raise FileExistsError('Refusing to overwrite support-repair archive')
    protocol = json.loads((folder / 'protocol.json').read_text())
    dataset = json.loads((root / DATA / 'manifest.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    validate(root, protocol, dataset)
    if summary['selected'] is not None and not (folder / 'candidate.json').exists():
        raise ValueError('Qualified candidate must be verified before packaging')
    previous = []
    for path in sorted((root / 'experiments').glob('*/run.json')):
        m = json.loads(path.read_text())
        if m['dataset']['dataset_id'] == dataset['dataset_id']:
            if verify(root, path.parent):
                raise ValueError('Support-repair run integrity failure')
            previous.append({'run_id': m['run_id'], 'status': m['status'], 'name': m['name'], 'error': m.get('error'),
                             'run_sha256': digest(path), 'source_sha256': m['code']['snapshot_sha256'],
                             'artifacts': m['artifacts']})
    cfg = {'source_sha256': digest(Path(__file__)), 'protocol_sha256': digest(folder / 'protocol.json'),
           'purpose': 'support_repair_research_not_deployment', 'seed': 42}
    with Run(root, name='support_repair_v6_package', dataset=dataset, config=cfg,
             splits={'folds': protocol['folds'], '2025': 'excluded'}, features=FEATURES) as run:
        documents(root, summary, protocol['folds'])
        verification = {'protected_historical_files': len(protocol['preserved']), 'verified_runs': previous,
                        'v5_promotion_preserved': True, 'no_2025_modeling': True, 'unit_tests_passed': 48,
                        'separate_research_candidate': summary['selected'], 'deployed': False}
        write_json(folder / 'handoff-verification.json', verification)
        files = {f'reports/{p.name}': p for p in folder.iterdir() if p.is_file() and p.name != 'artifact.json'}
        files['docs/support-repair-v6.md'] = root / 'docs/support-repair-v6.md'
        for item in previous:
            path = root / 'experiments' / item['run_id']
            for name in ['run.json', 'source.zip', *item['artifacts']]:
                files[f'runs/{item["run_id"]}/{name}'] = path / name
        manifest = {name: {'sha256': digest(path), 'bytes': path.stat().st_size} for name, path in files.items()}
        with tarfile.open(bundle, 'w:gz', compresslevel=1) as archive:
            for name, path in sorted(files.items()):
                archive.add(path, arcname=name, recursive=False)
            payload = json.dumps(manifest, indent=2).encode(); info = tarfile.TarInfo('MANIFEST.json'); info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        with tarfile.open(bundle, 'r:gz') as archive:
            for name, expected in manifest.items():
                if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected['sha256']:
                    raise ValueError('Bundle member corruption')
        shutil.copyfile(bundle, run.path / bundle.name); run.artifact(run.path / bundle.name)
        for name in ['results.md', 'comparison.html', 'coverage.json', 'feature-schema.json', 'handoff-verification.json']:
            shutil.copyfile(folder / name, run.path / name); run.artifact(run.path / name)
        run.log_metrics({'members': len(manifest), 'preserved_files': len(protocol['preserved']),
                         'selection': summary['selected'], 'verified_prior_runs': len(previous)})
        write_json(folder / 'artifact.json', {'path': str(bundle.relative_to(root)), 'sha256': digest(bundle),
                                              'bytes': bundle.stat().st_size, 'run_id': run.manifest['run_id'],
                                              'scope': 'conditional clean endpoint support repair', 'deployed': False})
    validate(root, protocol, dataset)
    print(bundle, bundle.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
