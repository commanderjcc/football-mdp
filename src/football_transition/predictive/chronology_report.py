"""Corrected-data evidence and explicit supersession, preserving historical reports."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .chronology_audit import different
from .chronology_research import FOLDS, PREDICTORS, validate_protocol
from .models import log_scores
from .tracking import Run, digest, verify, write_json
from .train import bootstrap

DIRECTORY = Path('reports/chronology-v3')


def replay(root, dataset, protocol):
    directory = root / DIRECTORY
    corrected = pd.read_parquet(root / 'data/processed/chronology-v3/plays.parquet', filters=[('season', '<=', 2024)])
    old_frame = pd.read_parquet(root / 'data/processed/plays.parquet', filters=[('season', '<=', 2024)])
    old_summary = json.loads((root / 'reports/v2/summary.json').read_text())
    summary = json.loads((directory / 'summary.json').read_text())
    losses, frames = [], []
    with Run(root, name='chronology_v3_legacy_forecast_replay', dataset=dataset,
             config={'protocol_sha256': digest(directory / 'protocol.json'),
                     'reporter_sha256': digest(Path(__file__)), 'purpose': 'label_rescore_not_selection', 'seed': 42},
             splits={'folds': FOLDS, '2025': 'excluded'}, features=dataset['recipe']['features']) as run:
        output = {'folds': [], 'candidates': {}, 'old_leader': old_summary['promotion'],
                  'corrected_leader': summary['promotion'], 'legacy_reports_superseded': True,
                  'note': 'Legacy saved forecasts rescored on corrected labels by exact game/play keys; '
                          'this is distinct from corrected-data retraining and does not use2025.',
                  'run_id': run.manifest['run_id']}
        for fold in FOLDS:
            old = old_frame[old_frame.season.isin(fold['assessment'])].reset_index(drop=True)
            new = corrected[corrected.season.isin(fold['assessment'])].reset_index(drop=True)
            original = json.loads((root / f"reports/v2/{fold['name']}.json").read_text())
            updated = json.loads((directory / f"{fold['name']}.json").read_text())
            old_run = root / 'experiments' / original['run_id']
            new_run = root / 'experiments' / updated['run_id']
            assert verify(root, old_run) == [] and verify(root, new_run) == []
            index = pd.MultiIndex.from_frame(old[['game_id', 'play_id']])
            lookup = index.get_indexer(pd.MultiIndex.from_frame(new[['game_id', 'play_id']]))
            assert len(old) == len(new) and (lookup >= 0).all()
            fold_report = {'name': fold['name'], 'rows': len(new), 'old_run': original['run_id'],
                           'corrected_run': updated['run_id'], 'candidates': {}}
            fold_losses = {}
            with np.load(old_run / 'assessment_forecasts.npz') as historical, np.load(new_run / 'assessment_forecasts.npz') as fresh:
                assert np.array_equal(historical['game'], old.game_id.to_numpy(dtype=str))
                assert np.array_equal(historical['play'], old.play_id.to_numpy())
                assert np.array_equal(fresh['game'], new.game_id.to_numpy(dtype=str))
                assert np.array_equal(fresh['play'], new.play_id.to_numpy())
                for name in old_summary['candidates']:
                    probabilities = historical[name]
                    original_loss = log_scores(probabilities, old)[lookup]
                    label_rescore = log_scores(probabilities[lookup], new)
                    item = {'original_report_nll': float(original_loss.mean()),
                            'legacy_weights_corrected_labels_nll': float(label_rescore.mean()),
                            'label_only_delta': bootstrap(new, label_rescore - original_loss)}
                    values = {'original': original_loss, 'label_rescore': label_rescore}
                    if name in PREDICTORS:
                        refit = log_scores(fresh[name], new)
                        item['corrected_refit_nll'] = float(refit.mean())
                        item['refit_minus_legacy_weights_same_corrected_labels'] = bootstrap(new, refit - label_rescore)
                        values['refit'] = refit
                    fold_report['candidates'][name] = item
                    fold_losses[name] = values
            output['folds'].append(fold_report)
            losses.append(fold_losses)
            frames.append(new)
        combined = pd.concat(frames, ignore_index=True)
        for name in old_summary['candidates']:
            original = np.concatenate([fold[name]['original'] for fold in losses])
            rescore = np.concatenate([fold[name]['label_rescore'] for fold in losses])
            item = {'original_nll': float(original.mean()), 'legacy_weights_corrected_labels_nll': float(rescore.mean()),
                    'label_only_delta': bootstrap(combined, rescore - original)}
            if name in PREDICTORS:
                refit = np.concatenate([fold[name]['refit'] for fold in losses])
                item['corrected_refit_nll'] = float(refit.mean())
                item['refit_minus_legacy_weights_same_corrected_labels'] = bootstrap(combined, refit - rescore)
            output['candidates'][name] = item
        output['leader_changed'] = output['old_leader'] != output['corrected_leader']
        run.log_metrics({'comparison': output})
        write_json(run.path / 'legacy-replay.json', output)
        run.artifact(run.path / 'legacy-replay.json')
        write_json(directory / 'legacy-replay.json', output)
    validate_protocol(root, protocol, dataset)
    return output


def write_chart(directory, summary, leader_text):
    baseline = summary['candidates']['v1_fixed']['nll']
    bars = []
    for name in PREDICTORS:
        x = summary['candidates'][name]
        value = x['nll']
        width = 10 + 90 * (value - min(v['nll'] for v in summary['candidates'].values())) / max(
            baseline - min(v['nll'] for v in summary['candidates'].values()), .00001)
        bars.append(f'<div class="row"><span>{name}</span><div class="track"><div class="bar" style="width:{width:.1f}%"></div></div><b>{value:.6f}</b></div>')
    chart = f'''<!doctype html><html><head><style>:root{{font-family:var(--font-sans)}}
*{{box-sizing:border-box}}h3{{font-size:16px}}p{{font-size:13px;line-height:1.5;color:var(--muted-foreground)}}
.row{{display:flex;gap:10px;align-items:center;margin:12px 0;font-size:12px}}.row span{{width:190px;flex-shrink:0}}
.track{{width:340px;max-width:40vw;flex:0 1 340px}}.bar{{height:18px;background:var(--chart-1);border-radius:3px}}b{{font-variant-numeric:tabular-nums}}
</style></head><body><h3>Chronology-corrected retrospective development · 2023–2024</h3>
<p>{leader_text.replace('**','')} Original v1/v2 reports and artifacts remain unchanged and are marked superseded.</p>
{''.join(bars)}<p>Corrected pooled joint NLL; lower is better. Bars use a truncated scale. Earlier calibration only; no 2025 evaluation.</p>
<p>Pre-2025 correction: 15 yard-bin labels, 25 physical displacements, 190 recorded next coordinates and 2,032 clock labels. Retained keys, actions and predictor values unchanged.</p>
</body></html>'''
    (directory / 'comparison.html').write_text(chart)


def main():
    root = Path.cwd()
    directory = root / DIRECTORY
    dataset = json.loads((root / 'data/processed/chronology-v3/manifest.json').read_text())
    protocol = json.loads((directory / 'protocol.json').read_text())
    validate_protocol(root, protocol, dataset)
    summary = json.loads((directory / 'summary.json').read_text())
    impact = json.loads((directory / 'impact.json').read_text())
    old_and_new = replay(root, dataset, protocol)
    folds = [json.loads((directory / f"{fold['name']}.json").read_text()) for fold in FOLDS]
    changed = pd.read_csv(directory / 'changed_rows.csv')
    timing = {}
    for year, group in changed.groupby('season'):
        old, new = group.old_game_clock_seconds, group.corrected_game_clock_seconds
        mask = different(old, new)
        timing[str(year)] = {'changed_retained_clock_labels': int(mask.sum()),
                             'missing_to_observed': int((old.isna() & new.notna()).sum()),
                             'observed_to_missing': int((old.notna() & new.isna()).sum()),
                             'observed_value_changed': int((mask & old.notna() & new.notna()).sum())}
    write_json(directory / 'timing-impact.json', timing)
    supersession = {
        'reason': 'play_id used as chronology despite NFL order_sequence corrections',
        'old_dataset_id': impact['old_dataset_id'], 'corrected_dataset_id': impact['new_dataset_id'],
        'superseded': ['reports/results.md', 'reports/test.json', 'reports/v2/results.md',
                       'reports/v2/summary.json', 'reports/deployment.json', 'reports/v2/candidate.json'],
        'status': 'Original values retained for provenance; conclusions about corrected-label performance '
                  'must use reports/chronology-v3. Original v1/v2 kernels contain superseded donor endpoints/timing.',
        'historical_2025': 'Already examined; not used for corrected model selection or a new untouched test.',
        'leading_candidate': summary['promotion'], 'leading_family_changed': old_and_new['leader_changed'],
        'corrected_dataset_manifest': str(DIRECTORY / 'dataset-manifest.json'),
        'corrected_results': str(DIRECTORY / 'results.md'), 'legacy_files_preserved': True,
    }
    write_json(directory / 'supersession.json', supersession)
    impact_rows = []
    for year, x in impact['by_season'].items():
        counts = x['changed_columns']
        impact_rows.append(f"| {year} | {x['retained_rows_after']:,} | {counts['yard_bin']} | "
                           f"{counts['ball_displacement']} | {counts['observed_next_actor_coordinate']} | "
                           f"{x['changed_game_clock_rows_retained']} |")
    comparison = []
    for name in PREDICTORS:
        x = summary['candidates'][name]
        ci = x['delta_vs_v1']['game_bootstrap_95_ci']
        original = old_and_new['candidates'][name]
        comparison.append(f"| {name} | {folds[0]['metrics'][name]['nll']:.6f} | "
                          f"{folds[1]['metrics'][name]['nll']:.6f} | {x['nll']:.6f} | "
                          f"{x['delta_vs_v1']['mean']:+.6f} [{ci[0]:+.6f}, {ci[1]:+.6f}] | "
                          f"{original['legacy_weights_corrected_labels_nll']:.6f} |")
    leading = summary['promotion']
    candidate = old_and_new['candidates'].get(leading)
    leader_text = (f"The leading family is **{leading}**, unchanged from the v2 study."
                   if not old_and_new['leader_changed'] else
                   f"The correction changes the selected family from {old_and_new['old_leader']} to **{leading}**.")
    source = protocol['legacy_preserved']
    text = f'''# Chronology correction and bounded corrected-data refit

**V1/v2 preparation and performance conclusions are superseded by this correction.**
Their datasets, tracked models, bundles, source snapshots and reports remain intact.
{leader_text} This is retrospective development evidence; no new untouched test
exists and no corrected model is evaluated or selected on2025.

## Root cause and policy

The [nflreadr dictionary](nflreadr-dictionary-pbp.csv) defines `order_sequence` as
"Column provided by NFL to fix out-of-order plays." `play_id` identifies a play;
it does not establish chronology. Both next-spot and clock-label preparation had
sorted on `play_id`.

Corrected preparation uses finite numeric `order_sequence` within each game.
Equal sequence values retain original source-row order without dropping distinct
play records. If any sequence is missing, nonnumeric or nonfinite, that entire
game uses original source order; other games still use valid sequence values.
Missing game/play keys and duplicate game/play keys raise errors. Clock or play-ID
sorting is never used as a fallback. Focused tests cover endpoint and clock
regressions, ties, whole-game fallback, invalid sequences and identifier failures.

All2021–2025 source rows have valid sequences. Twelve2021 rows tie across two games;
source order resolves these ties. No raw row is flagged deleted and no valid-spot
raw row lacks its half label in these snapshots. This audit fixes ordering; it
does **not** prove every complex penalty/recovery/endpoint assumption correct.

## Exact impact by game/play key

All retained keys, action labels, event labels, and predictor values are unchanged.
The next-coordinate column includes metadata for plays whose modeled displacement
continues to come from `yards_gained`; its change count is not a count of trained
yard-label changes. Changes to physical displacement can also be hidden by the
canonical zero mark used for scoring/penalty events.

| Season | Retained plays | Yard-bin changes | Physical displacement changes | Observed next-coordinate changes | Clock-label changes |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(impact_rows)}

Across2021–2024 this is15 changed yard bins,25 displacements,190 observed next
coordinates, and2,032 clock labels. Action coverage and common pre-snap feature
coverage remain identical. The2025 row is a data-correction audit only, with no
model-score assessment. [Impact details](impact.json), [all changed rows](changed_rows.csv),
[clock missingness/value changes](timing-impact.json), and
[preparation audit](preparation-audit.json) preserve exact affected keys and actions.

Reproduced examples: 2022_01_IND_HOU play4120 punt −9→+37 yards;
2023_03_IND_BAL play3909 kickoff −19→+55; 2024_18_CHI_GB play4036 kickoff +15→+45.

Preparation schema/recipe version2 writes to `data/processed/chronology-v3/` and
refuses to overwrite a registered destination. The [new manifest](dataset-manifest.json)
records the original raw source hashes plus preparation, chronology and timing
source hashes. New dataset identity: `{dataset['dataset_id']}`.
The old dataset remains at `data/processed/`, with content-addressed copies intact.

## Declared corrected-data comparison

Train2021/calibrate2022/assess2023; train2021–2022/calibrate2023/assess2024.
Only the useful existing physical LightGBM, normalized context CatBoost and
field-position empirical prior are refitted. Hyperparameters, seeds and calibration
strengths match the preceding study. No new model/feature grid is searched. Base
models stay fixed between earlier calibration and later assessment. All five
mixtures share exactly the same corrected plays. Fits are sequential, one CPU
thread. The [protocol](protocol.json) was committed before refitting.

Joint event/yard-bin NLL is lower-is-better. Deltas and game-bootstrap intervals
compare corrected-data refits to the fixed50/50 architecture on the same corrected
labels. The last column uses **old fitted weights** replayed on corrected labels;
it separates label rescoring from retraining/chronological row-order effects.
Intervals use2,000 game-cluster resamples and do not adjust for model selection.

| Candidate | 2023 corrected NLL | 2024 corrected NLL | Pooled corrected NLL | Delta vs corrected fixed blend [95% CI] | Old weights / corrected labels NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(comparison)}

[Legacy forecast replay](legacy-replay.json) includes every v2 forecast, including
negative feature experiments, rescored by exact corrected game/play keys. It is
**not** a refit of those rejected features. [2023](assess_2023.json) and
[2024](assess_2024.json) contain per-action scores, rare-event/tail proper scores,
reliability bins, common-coverage comparisons and paired uncertainty. The same
predeclared guards require both-fold improvement, a pooled interval upper bound
below−0.002, and no>5% rare/tail Brier deterioration where at least50 events occur.
[Summary](summary.json) records guard outcomes. A passing candidate is still a
development artifact and does not become the deployment automatically.

## Preservation and supersession

{len(source)} original files are guarded by exact hashes, including original raw/
prepared data, v1/v2 reports, serialized weights, forecast artifacts, manifests,
source archives and the v1 bundle. The superseded numbers have not been edited.
Use [the supersession record](supersession.json) to identify affected historical
conclusions. The original2025 assessment is historical and is not repeated as a
new untouched final test. The historical programs must be run from their archived
source snapshots if reproducing the old bug; live preparation uses corrected
chronology. The corrected candidate is packaged separately when available.
'''
    for a, b in [('on2025','on 2025'),('All2021','All 2021'),('Twelve2021','Twelve 2021'),
                 ('Across2021','Across 2021'),('is15','is 15'),('bins,25','bins, 25'),('displacements,190','displacements, 190'),
                 ('and2,032','and 2,032'),('The2025','The 2025'),('play4120','play 4120'),('play3909','play 3909'),
                 ('play4036','play 4036'),('version2','version 2'),('Train2021','Train 2021'),
                 ('calibrate2022','calibrate 2022'),('assess2023','assess 2023'),('calibrate2023','calibrate 2023'),
                 ('assess2024','assess 2024'),('fixed50/50','fixed 50/50'),('use2,000','use 2,000'),
                 ('below−','below −'),('no>5%','no >5%'),('least50','least 50'),('original2025','original 2025')]:
        text = text.replace(a, b)
    if candidate:
        ci = candidate['refit_minus_legacy_weights_same_corrected_labels']['game_bootstrap_95_ci']
        text += (f"\nFor the leading family, corrected refitting changes pooled NLL from "
                 f"{candidate['legacy_weights_corrected_labels_nll']:.6f} (old weights, corrected labels) to "
                 f"{candidate['corrected_refit_nll']:.6f}; paired delta "
                 f"{candidate['refit_minus_legacy_weights_same_corrected_labels']['mean']:+.6f} "
                 f"[{ci[0]:+.6f}, {ci[1]:+.6f}].\n")
    (directory / 'results.md').write_text(text)
    write_chart(directory, summary, leader_text)
    cfg = {'protocol_sha256': digest(directory / 'protocol.json'), 'reporter_sha256': digest(Path(__file__)),
           'summary_sha256': digest(directory / 'summary.json'), 'seed': 42}
    with Run(root, name='chronology_v3_corrected_report', dataset=dataset, config=cfg,
             splits={'folds': FOLDS, '2025': 'not_scored'}, features=dataset['recipe']['features']) as run:
        for name in ['results.md', 'supersession.json', 'legacy-replay.json', 'comparison.html', 'timing-impact.json']:
            shutil.copyfile(directory / name, run.path / name)
            run.artifact(run.path / name)
        run.log_metrics({'leading_candidate': leading, 'leading_family_changed': old_and_new['leader_changed']})
    validate_protocol(root, protocol, dataset)
    print(leader_text)


if __name__ == '__main__':
    main()
