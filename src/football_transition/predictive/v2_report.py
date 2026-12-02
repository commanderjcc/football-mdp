"""Human-readable retrospective v2 findings; leaves all v1 reports/artifacts intact."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .data import EVENTS
from .models import log_scores
from .tracking import Run, digest, write_json
from .train import bootstrap
from .v2_models import covered

NAMES = {'v1_fixed': 'Fixed v1 blend', 'fixed_prior10': 'Fixed 10% empirical prior',
         'global_calibrated': 'Earlier global calibration', 'action_shrunk': 'Shrunk action weights',
         'action_unshrunk_control': 'Unshrunk action control', 'geometry_blend': 'Geometry ablation',
         'personnel_main_blend': 'Personnel main effects',
         'personnel_interactions_blend': 'Personnel/box interactions'}


def uncertainty(root: Path, summary: dict, folds: list[dict]) -> dict:
    frames = pd.read_parquet(root / 'data/processed/plays.parquet', filters=[('season', '<=', 2024)])
    output = {'note': 'Paired game-cluster bootstrap on retrospective assessment folds; '
                      'intervals are descriptive and not corrected for selecting among candidates.',
              'by_candidate': {}}
    all_frames, all_losses, all_rare = [], {}, {}
    groups = {'turnover_event': ['interception', 'fumble_lost', 'defense_touchdown'],
              'offense_touchdown': ['offense_touchdown'], 'safety': ['safety'],
              'blocked_kick': ['punt_blocked', 'field_goal_blocked'], 'sack': ['sack']}
    for fold in folds:
        frame = frames[frames.season.isin(fold['fold']['assessment'])].reset_index(drop=True)
        run = root / 'experiments' / fold['run_id']
        with np.load(run / 'assessment_forecasts.npz') as stored:
            assert np.array_equal(stored['game'], frame.game_id.to_numpy(dtype=str))
            assert np.array_equal(stored['play'], frame.play_id.to_numpy())
            for name in summary['candidates']:
                p = stored[name]
                all_losses.setdefault(name, []).append(log_scores(p, frame))
                rare = {}
                for event_group, events in groups.items():
                    probability = p[:, [EVENTS.index(e) for e in events], :].sum(axis=(1, 2))
                    rare[event_group] = np.square(probability - frame.event.isin(events).to_numpy())
                all_rare.setdefault(name, []).append(rare)
        all_frames.append(frame)
    frame = pd.concat(all_frames, ignore_index=True)
    base = np.concatenate(all_losses['v1_fixed'])
    for name, values in all_losses.items():
        loss = np.concatenate(values)
        result = {'by_action': {}, 'rare_event_brier_deltas': {}}
        for action in sorted(frame.action.unique()):
            mask = frame.action.eq(action).to_numpy()
            result['by_action'][action] = {'rows': int(mask.sum()), 'nll': float(loss[mask].mean()),
                                            'delta_vs_v1': bootstrap(frame.loc[mask], loss[mask] - base[mask])}
        c = covered(frame)
        result['common_coverage_delta'] = bootstrap(frame.loc[c], loss[c] - base[c])
        for group in groups:
            brier = np.concatenate([r[group] for r in all_rare[name]])
            reference = np.concatenate([r[group] for r in all_rare['v1_fixed']])
            result['rare_event_brier_deltas'][group] = bootstrap(frame, brier - reference)
        output['by_candidate'][name] = result
    return output


def write_report(root: Path):
    directory = root / 'reports/v2'
    summary = json.loads((directory / 'summary.json').read_text())
    folds = [json.loads((directory / f"{fold['name']}.json").read_text())
             for fold in summary['protocol']['folds']]
    intervals = uncertainty(root, summary, folds)
    write_json(directory / 'uncertainty.json', intervals)
    rows = []
    for name, value in summary['candidates'].items():
        ci = value['delta_vs_v1']['game_bootstrap_95_ci']
        fold_losses = [f['metrics'][name]['nll'] for f in folds]
        rows.append(f"| {NAMES[name]} | {fold_losses[0]:.5f} | {fold_losses[1]:.5f} | {value['nll']:.5f} | "
                    f"{value['delta_vs_v1']['mean']:+.5f} [{ci[0]:+.5f}, {ci[1]:+.5f}] | "
                    f"{value['common_coverage_delta']:+.5f} |")
    rare = []
    for name in summary['candidates']:
        for metric in ['turnover_event', 'offense_touchdown', 'blocked_kick', 'gain_at_least_20', 'gain_negative']:
            values = [f['metrics'][name]['rare_tail'][metric] for f in folds]
            rows_count = sum(v['rows'] for v in values)
            brier = sum(v['brier'] * v['rows'] for v in values) / rows_count
            rare.append(f"| {NAMES[name]} | {metric} | {sum(v['observed_count'] for v in values)} | "
                        f"{sum(v['expected_count'] for v in values):.1f} | {brier:.6f} |")
    decision = summary['promotion']
    conclusion = ('**Retain v1.** No candidate clears the predeclared improvement and calibration guards.'
                  if decision == 'retain_v1' else
                  f"**{NAMES[decision]} clears the development guards.** This is a candidate for later "
                  'validation; v1 deployment has not been replaced and no new untouched final test exists.')
    common = sum(f['common_coverage_rows'] for f in folds)
    candidate_note = (
        'A forecast-replayed latest-fold kernel is available through '
        '[candidate metadata](candidate.json). It retains the exact earlier training '
        'and calibration years; it is a development artifact, not a new deployment or final test.'
        if (directory / 'candidate.json').exists() else
        'No new deployment artifact is selected; the v1 kernels remain available.'
    )
    text = f'''# Bounded second batch: retrospective chronological development

{conclusion}

The 2025 outcomes and v1 test report had already been examined before this batch.
No 2025 rows are read by this study. These folds provide **retrospective development
evidence**, not an independent final-test result. V1 source snapshots, reported
results, selected weights, and the packaged kernels retain their exact hashes.

## Declared design

- Fold A: train 2021, calibrate mixture weights on 2022, assess 2023.
- Fold B: train 2021–2022, calibrate on 2023, assess 2024.
- Base models stay fixed between calibration and assessment. CatBoost uses the
  v1-selected 260 trees/depth5, LightGBM uses 220 trees/12 leaves. No early stopping
  on assessment or calibration; seed42. Fits run sequentially with one CPU thread.
- The historical v1 architecture was itself selected on 2024; this hindsight is
  another reason these assessments cannot be called untouched tests.
- All candidates use the same {summary['assessment_rows']:,} assessment plays.
  The common pre-snap coverage slice contains {common:,} run/dropback plays. It is
  determined only from personnel/box availability, never outcome availability.
- [The protocol](protocol.json) was committed before training. Source/data hashes,
  package versions, seeds, complete forecasts and fitted artifacts are registered
  under each base and assessment run in the existing experiment tracker.

## Proper scores

Joint event/yard-bin NLL is lower-is-better. Paired deltas are candidate minus the
fixed v1 architecture under the same fold. Intervals use a game-cluster bootstrap,
2,000 resamples, seed42; they do not adjust for multiple candidate comparisons.

| Candidate | 2023 NLL | 2024 NLL | Pooled NLL | Paired delta [95% CI] | Common-coverage delta |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

## Calibration and ablations

Global weights minimize summed earlier-calibration negative log likelihood plus
`(200/2) * sum((weights - [.5,.5,0])**2)` over LightGBM/CatBoost/empirical
components. Action-specific weights use the same objective with L2 strength 500
toward those global weights; actions
with fewer than 100 calibration plays inherit the global mixture. An unshrunk
control uses the same minimum support. Fixed 10% prior mixing is a smoothing
control. All weights and support counts are in each fold report.

The geometry ablation adds own-goal distance, inverse opponent-goal distance,
nearest-goal distance and action-gated field-goal distance. The personnel main
effects ablation adds numeric normalized RB+FB, TE, WR, DB and front counts. The
interaction ablation adds three box/personnel proxies to that main-effects
control. It does **not** infer actual blocking assignments. Every feature ablation
uses the same tree count, depth, regularization, prior smoothing, training keys,
and fixed 50/50 blend as its corresponding control. Tactical state, post-snap
pressure, realized pass depth, and observed coverage remain excluded.

[Per-action and clustered uncertainty](uncertainty.json), [coverage](coverage.json),
[2023 assessment](assess_2023.json) and [2024 assessment](assess_2024.json) provide
all comparisons, reliability bins, rare-event scores and the interaction-versus-
main-effects paired ablation. Rare-event Brier intervals also cluster by game.
The `turnover_event` diagnostic is the canonical label group of interception,
lost fumble and opponent touchdown (including kick returns); it is not a complete
rules-level possession-change label. Tail metrics condition on nonpenalty
scrimmage outcomes with known displacement;
terminal scoring geometry is accounted for. They do not assess the complete
donor-return or penalty distribution.

| Candidate | Event/tail | Observed count | Expected count | Brier ↓ |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(rare)}

## Retention rule and limits

A candidate must improve both folds, have a pooled paired NLL interval with upper
endpoint below -0.002, and avoid >5% relative rare-event/tail Brier degradation in
any fold metric with at least 50 observed events. This is a fixed development
screen, not a proof of superiority. Rare actions and rare events remain uncertain;
2024 kickoff changes introduce a genuine chronological shift. A useful aggregate
gain can coexist with a loss for particular actions. No v2 score is reported on
2025, no v1 artifact is overwritten, and no candidate becomes the deployed model
automatically.

{candidate_note}

Reproduce from the repository root with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m football_transition.predictive.v2_research run`
and `uv run python -m football_transition.predictive.v2_report`. The declared protocol and
source definitions are checked before reuse; completed runs and native training
checkpoints support restart. Exact local fitted artifacts remain in `experiments/`.
'''
    (directory / 'results.md').write_text(text)
    # Chart uses semantic, inline theme variables and preserves all numerical results in JSON.
    bars = []
    for name, value in summary['candidates'].items():
        if name == 'v1_fixed':
            continue
        delta = value['delta_vs_v1']['mean']
        lo, hi = value['delta_vs_v1']['game_bootstrap_95_ci']
        # Fixed symmetric span will be scaled once to show all intervals.
        bars.append((name, delta, lo, hi))
    span = max(abs(x) for _, _, lo, hi in bars for x in [lo, hi]) * 1.15
    svg = ['<svg viewBox="0 0 700 340" role="img" aria-label="Paired retrospective development log loss changes and 95 percent game clustered intervals">']
    svg.append('<line x1="460" y1="10" x2="460" y2="295" stroke="var(--muted-foreground)" stroke-dasharray="3 4"/>')
    for i, (name, mean, lo, hi) in enumerate(bars):
        y = 28 + 38 * i
        x = lambda value: 460 + value / span * 210
        color = 'var(--chart-1)' if hi < 0 else 'var(--chart-2)'
        svg.append(f'<text x="0" y="{y+4}" fill="var(--foreground)" font-size="13">{NAMES[name]}</text>'
                   f'<line x1="{x(lo):.1f}" y1="{y}" x2="{x(hi):.1f}" y2="{y}" stroke="{color}" stroke-width="3"/>'
                   f'<circle cx="{x(mean):.1f}" cy="{y}" r="4" fill="{color}"/>')
    for value in [-span, 0, span]:
        svg.append(f'<text x="{460+value/span*210:.1f}" y="320" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">{value:+.4f}</text>')
    svg.append('</svg>')
    chart = f'''<!doctype html><html><head><meta charset="utf-8"><style>
:root{{font-family:var(--font-sans)}}*{{box-sizing:border-box}}h3{{font-size:16px}}
p{{font-size:13px;line-height:1.5;color:var(--muted-foreground)}}svg{{display:block;width:100%;height:340px}}
</style></head><body><h3>Second batch · retrospective 2023–2024 development</h3>
<p>{conclusion.replace('**', '')} No 2025 evaluation or v1 deployment changes.</p>{''.join(svg)}
<p>Change in joint NLL versus the fixed v1 architecture; negative is better. Points are paired means; lines are 95% game-bootstrap intervals. Multiple-comparison selection is not adjusted.</p>
</body></html>'''
    (directory / 'comparison.html').write_text(chart)
    print(conclusion)


def main():
    root = Path.cwd()
    directory = root / 'reports/v2'
    summary = json.loads((directory / 'summary.json').read_text())
    dataset = json.loads((root / 'data/processed/manifest.json').read_text())
    with Run(root, name='v2_retrospective_diagnostics', dataset=dataset,
             config={'protocol_sha256': digest(directory / 'protocol.json'),
                     'summary_sha256': digest(directory / 'summary.json'),
                     'reporter_sha256': digest(Path(__file__)), 'seed': 42, 'bootstrap_resamples': 2000},
             splits={'folds': summary['protocol']['folds'], 'evidence': summary['evidence_kind']},
             features=summary['protocol']['candidates'][0]['features']) as run:
        write_report(root)
        for name in ['summary.json', 'uncertainty.json', 'results.md', 'comparison.html']:
            destination = run.path / name
            shutil.copyfile(directory / name, destination)
            run.artifact(destination)
        run.log_metrics({'baseline_nll': summary['candidates']['v1_fixed']['nll'],
                         'development_decision': summary['promotion']})
        write_json(directory / 'diagnostics-run.json', {'run_id': run.manifest['run_id']})


if __name__ == '__main__':
    main()
