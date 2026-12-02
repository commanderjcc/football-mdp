"""Exact-yard diagnostics, negative results and predeclared completion selection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .exact_yards import GRID, KINDS, losses, scores
from .exact_yards_data import DATA, REPORT
from .exact_yards_research import validate
from .tracking import Run, digest, verify, write_json
from .train import bootstrap


def load(root, fold):
    output = json.loads((root / REPORT / f'{fold["name"]}.json').read_text())
    directory = root / 'experiments' / output['run_id']
    if verify(root, directory):
        raise ValueError('Exact-yard run integrity failure')
    with np.load(directory / 'forecasts.npz') as stored:
        frame = pd.DataFrame({'game_id': stored['game'], 'play_id': stored['play'], 'action': stored['action'],
                              'event': stored['event'], 'exact_yards': stored['truth'],
                              'yardline_100': stored['field']})
        pred = {kind: {name: stored[f'{kind}_{name}'] for name in
                       ['pmf', 'observed_joint', 'interpolation', 'pool_backoff']} for kind in KINDS}
    return output, frame, pred


def paired(frame, first, control):
    a, an = losses(first, frame)
    b, bn = losses(control, frame)
    finite = np.isfinite(an).all() and np.isfinite(bn).all()
    return {'crps': bootstrap(frame, a - b),
            'joint_nll': bootstrap(frame, an - bn) if finite else None,
            'joint_nll_unavailable_reason': None if finite else 'At least one full-cohort NLL is infinite; '
                                                               'no finite-subset replacement or clipping.',
            'new_zero_mass': int(((first['observed_joint'] == 0) & (control['observed_joint'] > 0)).sum())}


def calibration(pred, frame):
    p = pred['pmf']; cdf = np.cumsum(p, axis=1)
    truth = frame.exact_yards.to_numpy(dtype=int)
    idx = truth + 100
    mass = p[np.arange(len(p)), idx]
    upper = cdf[np.arange(len(p)), idx]
    rng = np.random.default_rng(42)
    pit = upper - mass + rng.random(len(p)) * mass
    intervals = {}
    for level in [.5, .8, .9, .95]:
        low = np.argmax(cdf >= (1 - level) / 2, axis=1)
        high = np.argmax(cdf >= (1 + level) / 2, axis=1)
        lower_cdf = np.where(low > 0, cdf[np.arange(len(p)), np.maximum(low - 1, 0)], 0)
        implied = cdf[np.arange(len(p)), high] - lower_cdf
        intervals[str(level)] = {'observed_coverage': float(((idx >= low) & (idx <= high)).mean()),
                                 'forecast_implied_coverage': float(implied.mean()),
                                 'mean_width_yards': float((high - low).mean())}
    intra = {}
    for threshold in [6, 8, 12, 25]:
        prob = p[:, GRID >= threshold].sum(axis=1); observed = truth >= threshold
        intra[str(threshold)] = {'observed': int(observed.sum()), 'forecast_count': float(prob.sum()),
                                 'brier': float(((prob - observed) ** 2).mean()),
                                 'use': 'additional descriptive within-bin check, not selection guard'}
    return {'randomized_pit_deciles': np.histogram(pit, np.linspace(0, 1, 11))[0].tolist(),
            'intervals': intervals, 'within_bin_thresholds': intra}


def guard(first, control):
    failures = []
    for threshold, x in first['thresholds'].items():
        b = control['thresholds'][threshold]
        if x['observed'] >= 50 and first['rows'] - x['observed'] >= 50 and x['brier'] > 1.05 * b['brier']:
            failures.append(threshold)
    return failures


def main():
    root = Path.cwd(); folder = root / REPORT
    if (folder / 'summary.json').exists():
        raise FileExistsError('Refusing to overwrite exact-yard report')
    protocol = json.loads((folder / 'protocol.json').read_text())
    dataset = json.loads((root / DATA / 'manifest.json').read_text())
    validate(root, protocol, dataset)
    folds = [load(root, fold) for fold in protocol['folds']]
    frame = pd.concat([f for _, f, _ in folds], ignore_index=True)
    pred = {kind: {name: np.concatenate([p[kind][name] for _, _, p in folds]) for name in
                   ['pmf', 'observed_joint', 'interpolation', 'pool_backoff']} for kind in KINDS}
    config = {'protocol_sha256': digest(folder / 'protocol.json'), 'reporter_sha256': digest(Path(__file__)),
              'fold_runs': [output['run_id'] for output, _, _ in folds], 'seed': 42}
    with Run(root, name='exact_yards_v5_report', dataset=dataset, config=config,
             splits={'folds': protocol['folds'], '2025': 'excluded'}, features=['action', 'yardline_100']) as run:
        result = {'run_id': run.manifest['run_id'], 'matched_rows': len(frame), 'metrics': {}, 'paired': {},
                  'folds': {}, 'promotion': 'donor_exact', 'selection_checks': {},
                  'evidence': 'Retrospective pre2025 development; conditional clean observed endpoint cohort.',
                  'preserved_files': len(protocol['preserved']), 'bin_event_probabilities_fixed': True,
                  'score_approximation': 'Analytic finite-support yard law; no Monte Carlo score approximation. '
                                         'Integer donor/field assumptions checked; floating arithmetic only.'}
        detail = {}
        groups = {}
        for kind in KINDS:
            result['metrics'][kind] = scores(pred[kind], frame)
            result['paired'][kind] = paired(frame, pred[kind], pred['donor_exact'])
            detail[kind] = calibration(pred[kind], frame)
            groups[kind] = {}
            field_groups = frame.assign(field_bucket=(frame.yardline_100 // 10).astype(int))
            for columns in [['action'], ['action', 'event'], ['action', 'field_bucket']]:
                for key, idx in field_groups.groupby(columns, observed=True).indices.items():
                    name = '|'.join(map(str, key if isinstance(key, tuple) else (key,)))
                    group_pred = {k: v[idx] for k, v in pred[kind].items()}
                    groups[kind][name] = {**scores(group_pred, frame.iloc[idx]),
                                         'calibration': calibration(group_pred, frame.iloc[idx]),
                                         'delta_vs_baseline': paired(frame.iloc[idx], group_pred,
                                                                    {k: v[idx] for k, v in pred['donor_exact'].items()})}
        result['paired']['field_versus_hierarchy'] = paired(frame, pred['field_shrunk'], pred['hierarchical'])
        for output, f, p in folds:
            result['folds'][output['fold']['name']] = {kind: scores(p[kind], f) for kind in KINDS}
        for kind in KINDS[1:]:
            delta = result['paired'][kind]['crps']
            fold_deltas = [scores(p[kind], f)['exact_yard_crps'] - scores(p['donor_exact'], f)['exact_yard_crps']
                           for _, f, p in folds]
            failed_guards = {out['fold']['name']: guard(scores(p[kind], f), scores(p['donor_exact'], f))
                             for out, f, p in folds}
            passes = (all(d < 0 for d in fold_deltas) and delta['game_bootstrap_95_ci'][1] < -.005
                      and not any(failed_guards.values()) and result['paired'][kind]['new_zero_mass'] == 0)
            result['selection_checks'][kind] = {'passes': passes, 'fold_crps_deltas': fold_deltas,
                                               'tail_guard_failures': failed_guards}
        field_delta = result['paired']['field_versus_hierarchy']['crps']
        field_guard = [guard(scores(p['field_shrunk'], f), scores(p['hierarchical'], f)) for _, f, p in folds]
        field_pass = (field_delta['game_bootstrap_95_ci'][1] < -.002 and not any(field_guard)
                      and all(scores(p['field_shrunk'], f)['exact_yard_crps'] <
                              scores(p['hierarchical'], f)['exact_yard_crps'] for _, f, p in folds))
        result['field_vs_hierarchy_passes'] = field_pass
        if result['selection_checks']['hierarchical']['passes']:
            result['promotion'] = 'hierarchical'
        if result['selection_checks']['field_shrunk']['passes'] and field_pass:
            result['promotion'] = 'field_shrunk'
        zero_rows = frame.loc[pred['donor_exact']['observed_joint'] == 0].copy()
        for kind in KINDS:
            zero_rows[kind + '_joint_mass'] = pred[kind]['observed_joint'][pred['donor_exact']['observed_joint'] == 0]
        zero_rows.to_csv(folder / 'zero-mass-observations.csv', index=False)
        write_json(folder / 'summary.json', result)
        write_json(folder / 'calibration.json', detail)
        write_json(folder / 'group-calibration.json', groups)
        table = []
        for kind in KINDS:
            m = result['metrics'][kind]; ci = result['paired'][kind]['crps']['game_bootstrap_95_ci']
            nll = 'infinite' if m['joint_nll_infinite'] else f'{m["joint_event_exact_yard_nll"]:.6f}'
            table.append(f'| {kind} | {m["exact_yard_crps"]:.6f} | {nll} | '
                         f'{m["zero_observed_joint_mass"]} | '
                         f'{result["paired"][kind]["crps"]["mean"]:+.6f} [{ci[0]:+.6f}, {ci[1]:+.6f}] |')
        text = f'''# Exact-yard completion on corrected chronology

**Selected by the predeclared guards: {result['promotion']}.** This is a conditional
clean run/dropback endpoint study, not a full MDP transition or new untouched test.
All v1–v4 artifacts remain preserved; no2025 rows are modeled or assessed.

The actual baseline sampler has an analytically reconstructed finite yard PMF.
It includes feasibility-if-any filtering, conditional donor pools/backoffs,
successive timing preferences, exp(-field distance/8) weights and integer-uniform
fallback mass. Fixed incomplete/scoring marks use query geometry, not bin
midpoints. The old timing preferences are reproduced as sampler behavior only.
No Monte Carlo approximation is used in any score.

All three candidates keep the same event/bin probabilities, explicitly
conditioned on clean mechanisms and renormalized after removing penalty mass.
Training-only completions use a smoothed action/event/bin hierarchy and a modest
ten-yard field-bucket extension. Missing targets and unclean records are counted
in [coverage](coverage.json); zero-probability observations are never omitted.
Nonfixed action/event support requires20 training labels; rule endpoints remain
deterministic. All{len(frame):,} assessed labels use identical rows.

| Law | Exact yard CRPS ↓ | Discrete joint event/yard NLL ↓ | Zero joint mass rows | CRPS delta vs donor [95% game CI] |
| --- | ---: | ---: | ---: | --- |
{chr(10).join(table)}

An unsmoothed donor law can assign exactly zero probability to an observed yard
within an otherwise supported event/bin. That makes its full-cohort joint log
loss infinite. [Every such observation](zero-mass-observations.csv) is retained;
the JSON reports null plus explicit infinite flags/counts, with no probability
floor or finite-subset score presented as a replacement. A finite NLL for a
completion resolves those support holes; it does not by itself satisfy the
predeclared CRPS promotion rule. The declared rule retains the baseline unless
both-fold CRPS improvements, a pooled upper95% bound below-.005 yards and tail
guards pass. Field complexity additionally needs an upper bound below-.002 yards
versus the hierarchy. [All positive/negative checks](summary.json) are retained.

The folds train2021/calibrate2022/assess2023 and train2021–2022/calibrate2023/
assess2024. Only the existing mechanism weights use earlier calibration; new
completion parameters were fixed before fitting. Confidence intervals use2000
paired game-cluster resamples, seed42, and do not adjust for selection. Per-action,
event and field-bucket results, threshold Brier scores, randomized PIT and
discrete forecast-implied interval coverage appear in [group calibration](group-calibration.json)
and [pooled calibration](calibration.json). Missingness and clean-record selection
may be informative. Extreme-field/rare outcomes and unobserved tails remain limited.

Scores condition on clean event probability; removed penalty mass is reported
per fold, not silently assigned a yard. This cannot estimate missing intended
actions or solve penalty hazards. Endpoint draws do not identify duration,
out-of-bounds, recovery chains or controller runoff. Synthetic endpoint samples
must cite the trained distribution artifact, with no invented historical donor
identity or attached donor marks. Existing kernels remain unchanged.

Exact source snapshots, raw/parent/dataset hashes, seeds, configuration, folds,
forecasts, trained laws and negative outcomes are retained in the tracker.
See [protocol](protocol.json), [manifest](dataset-manifest.json),
[2023 assessment](assess_2023.json), [2024 assessment](assess_2024.json),
and the [reproduction guide](../../docs/exact-yards-v5.md).
'''
        (folder / 'results.md').write_text(text)
        # A fixed-axis delta chart makes the small completion changes visible without hiding uncertainty.
        rows = []
        for kind in KINDS[1:]:
            item = result['paired'][kind]['crps']; lo, hi = item['game_bootstrap_95_ci']; mean = item['mean']
            def pos(value):
                return 50 + value / .02 * 46
            rows.append(f'<div class="row"><span>{kind}</span><div class="axis">'
                        f'<i style="left:{pos(lo):.3f}%;width:{pos(hi)-pos(lo):.3f}%"></i>'
                        f'<b style="left:{pos(mean):.3f}%"></b></div>'
                        f'<small>{mean:+.5f} [{lo:+.5f}, {hi:+.5f}]</small></div>')
        html = '<style>body{font:14px var(--font-sans);color:var(--foreground);margin:0}' \
               '.row{display:grid;grid-template-columns:118px 1fr;gap:8px;margin:20px 0}' \
               '.axis{position:relative;height:20px;border-bottom:1px solid var(--border)}' \
               '.axis:after{content:"";position:absolute;left:50%;height:20px;border-left:1px solid var(--muted)}' \
               'i{position:absolute;top:8px;height:4px;background:var(--chart-1)}' \
               'b{position:absolute;top:5px;width:9px;height:9px;background:var(--chart-2);border-radius:50%}' \
               'small{grid-column:2;color:var(--muted-foreground)}p{line-height:1.5;color:var(--muted-foreground)}</style>'
        html += '<h3>Exact-yard completion · retrospective2023–2024</h3>' \
                '<p>CRPS change vs the actual donor law, with95% paired game-cluster intervals. ' \
                'Lower is better; center line is zero. Axis−0.02 to+0.02 yards.</p>' + ''.join(rows)
        html += f'<p>{len(frame):,} identical clean run/dropback labels; event/bin probabilities fixed. ' \
                f'Predeclared selection: {result["promotion"]}. Baseline has ' \
                f'{result["metrics"]["donor_exact"]["zero_observed_joint_mass"]} zero joint-mass observations ' \
                '(infinite joint log loss); both smoothed completions have finite joint log loss. ' \
                'No2025 evaluation or full-game transition claim.</p>'
        (folder / 'comparison.html').write_text(html)
        for name in ['summary.json', 'calibration.json', 'group-calibration.json', 'zero-mass-observations.csv',
                     'results.md', 'comparison.html']:
            (run.path / name).write_bytes((folder / name).read_bytes())
            run.artifact(run.path / name)
        run.log_metrics({'summary': result})
    validate(root, protocol, dataset)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
