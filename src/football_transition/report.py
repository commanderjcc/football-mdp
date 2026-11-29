"""Export reproducible experiment summaries and an inline comparison chart."""
from __future__ import annotations

import html
import json
from pathlib import Path

from .tracking import write_json


def main() -> None:
    root = Path.cwd()
    directory = root / 'reports'
    selection = json.loads((directory / 'selection.json').read_text())
    test = json.loads((directory / 'test.json').read_text())
    manifest = json.loads((root / 'data/processed/manifest.json').read_text())
    audit = json.loads((root / 'data/processed/audit.json').read_text())
    write_json(directory / 'dataset-manifest.json', manifest)
    write_json(directory / 'data-audit.json', audit)
    selected = selection['selection']
    write_json(directory / 'timing-audit.json', test['donor_timing_coverage'])
    model, baseline = test['model'], test['baseline']
    field = test['field_baseline']
    field_ci = test['paired_nll_delta_vs_field_baseline']['game_bootstrap_95_ci']
    improvement = 100 * (baseline['nll'] - model['nll']) / baseline['nll']
    ci = test['paired_nll_delta_vs_action_baseline']['game_bootstrap_95_ci']
    names = ' + '.join(f"{w:g} × {c['name']}" for c, w in zip(selected['components'], selected['weights'], strict=True))
    table = ['| Candidate | 2024 validation NLL ↓ |', '| --- | ---: |']
    for row in sorted(selection['candidates'], key=lambda r: r['nll']):
        table.append(f"| {row['name']} | {row['nll']:.5f} |")
    action_table = ['| Action | Test plays | Selected NLL ↓ | Field baseline NLL ↓ | Action baseline NLL ↓ |',
                    '| --- | ---: | ---: | ---: | ---: |']
    for action, metrics in sorted(model['by_action'].items()):
        action_table.append(f"| {action} | {metrics['rows']:,} | {metrics['nll']:.5f} | "
                            f"{field['by_action'][action]['nll']:.5f} | {baseline['by_action'][action]['nll']:.5f} |")
    coverage = ['| Season | Retained plays | Raw rows | Unassigned penalty rows | Measured duration coverage |',
                '| --- | ---: | ---: | ---: | ---: |']
    for year, a in audit.items():
        coverage.append(f"| {year} | {a['retained_rows']:,} | {a['raw_rows']:,} | "
                        f"{a['unassigned_penalty_rows']:,} | {100*a['live_seconds_coverage']:.1f}% |")
    text = f'''# Experiment results

Selected on 2024 validation: **{names}** (joint event/yard-bin NLL **{selected['nll']:.5f}**).
Candidate selection used 2021–2023 training only. All model/ensemble choices were
fixed before the 2025 holdout. The selected configuration was then refitted on
2021–2024 for this test. Ensembles use a validation-only 0.25 weight grid among the
three best single candidates. Personnel-normalized candidates were added after
observing source notation drift on validation. Two unfinished CatBoost runs were
interrupted by a server restart and replaced by completed one-hot categorical
comparisons; failed experiments remain in the local registry.

## Independent 2025 test

- {model['rows']:,} held-out plays.
- Selected joint NLL: **{model['nll']:.5f}**; action-only baseline: **{baseline['nll']:.5f}**.
- Field-position empirical baseline NLL: **{field['nll']:.5f}**. Paired selected-minus-field
  95% interval: [{field_ci[0]:.5f}, {field_ci[1]:.5f}].
- NLL reduction versus action-only: **{improvement:.2f}%**. This is a relative log-loss reduction, not accuracy.
- Paired selected-minus-baseline NLL: {test['paired_nll_delta_vs_action_baseline']['mean']:.5f};
  game-bootstrap 95% interval [{ci[0]:.5f}, {ci[1]:.5f}], 2,000 resamples, seed42.
- Event Brier score: {model['event_brier']:.5f} (baseline {baseline['event_brier']:.5f}).
- Approximate nonpenalty scrimmage yard CRPS: {model['scrimmage_binned_yard_crps']:.3f}
  yards (baseline {baseline['scrimmage_binned_yard_crps']:.3f}); bins reconstructed at midpoints.
- Truth rows receiving only the numerical likelihood floor: {model['zero_probability_truth_rows']}.

{chr(10).join(action_table)}

## Validation leaderboard

The holdout was evaluated for the selected model and the two predefined baselines,
not used to rank these candidates. Negative log likelihood is lower-is-better.

{chr(10).join(table)}

## Data coverage

{chr(10).join(coverage)}

Dataset SHA-256 identity: `{manifest['dataset_id']}`.
The committed [manifest](dataset-manifest.json) records original URLs, source terms,
retrieval/registration metadata, and hashes for every source and prepared file.
The [audit](data-audit.json) records exclusions and missingness.
The [timing audit](timing-audit.json) separates stopped-clock observations/zero-time
tries, wall-duration proxy fallbacks, and missing timing by action. Clock values
are target-only; no clock or tactical state enters the predictors.

## Artifacts and reproduction

- Evaluated kernel: `{test['kernel_path']}`.
- Evaluated run: `{test['run_id']}`. Its run manifest, source archive, model, and test
  forecast file are in `experiments/<run-id>/`.
- `evaluated_model.json` points to weights trained through2024. If present,
  `deployment.json` points to the later all-data refit; that exact artifact does
  **not** have an independent holdout season.
- Every run stores exact source bytes and dataset/artifact hashes. Interrupted
  preparation/model-development experiments remain recorded as failed runs.
- Reproduce with `uv sync --locked`, `uv run football-data`,
  `uv run football-train search`, `uv run football-train test` and optionally
  `uv run football-train deploy`. An existing selection/test report is protected
  against overwrite. In a fresh reproduction checkout, first archive the committed
  reference reports with `mkdir -p experiments` then
  `mv reports experiments/reference-reports`; rerun the pipeline to create a new
  report set. Do not treat repeated testing on this season as fresh evidence.

The model has a broad action space, not playbook/defensive-call granularity. It
requires the MDP to resolve rules, penalties, ambiguous kick recovery chains and
clock runoff. Durations and auxiliary donor marks are not independently selected
by the primary likelihood objective. New kickoff rules and sparse action/field
combinations remain limitations. See [the complete contract](../docs/model.md).
'''
    (directory / 'results.md').write_text(text)
    singles = [r for r in selection['candidates'] if 'config' in r]
    values = [(r['name'], r['nll']) for r in singles]
    values.append(('selected model', selected['nll']))
    bars = []
    lo = min(v for _, v in values) - .01
    hi = max(v for _, v in values)
    for i, (name, value) in enumerate(sorted(values, key=lambda x: x[1])):
        width = 40 + 220 * (value - lo) / (hi - lo)
        color = 'var(--chart-1)' if name == 'selected model' else 'var(--chart-2)'
        bars.append(f'<div class="row"><span>{html.escape(name)}</span><div class="track">'
                    f'<div class="bar" style="width:{width:.0f}px;background:{color}"></div></div>'
                    f'<strong>{value:.4f}</strong></div>')
    document = f'''<!doctype html><html><head><meta charset="utf-8"><style>
:root{{font-family:var(--font-sans)}}*{{box-sizing:border-box}}h3{{font-size:16px;margin:12px 0}}
p{{color:var(--muted-foreground);font-size:13px;line-height:1.5}}.row{{display:flex;gap:10px;align-items:center;margin:7px 0;font-size:12px}}
.row span{{width:165px;flex-shrink:0;overflow-wrap:anywhere}}.track{{width:260px;max-width:38vw}}.bar{{height:16px;max-width:100%;border-radius:3px}}
strong{{font-variant-numeric:tabular-nums}}.test{{display:flex;gap:25px;margin:16px 0}}.stat{{font-size:26px;font-weight:650}}
.stat small{{display:block;font-size:12px;font-weight:400;color:var(--muted-foreground)}}
</style></head><body>
<h3>2025 holdout · {model['rows']:,} plays</h3><div class="test">
<div class="stat">{model['nll']:.4f}<small>Selected model NLL ↓</small></div>
<div class="stat">{baseline['nll']:.4f}<small>Action baseline NLL ↓</small></div>
<div class="stat">{field['nll']:.4f}<small>Field baseline NLL ↓</small></div></div>
<p>Paired NLL change: {test['paired_nll_delta_vs_action_baseline']['mean']:.4f}; game-bootstrap 95% CI [{ci[0]:.4f}, {ci[1]:.4f}].</p>
<h3>2024 validation · model selection</h3>{''.join(bars)}
<p>Lower is better. Bars use a truncated scale starting near {lo:.2f}. Selection and blend weights were fixed before the 2025 test.</p>
</body></html>'''
    (directory / 'comparison.html').write_text(document)


if __name__ == '__main__':
    main()
