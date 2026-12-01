"""Timing-feasibility boundaries and clustered validation on supported stop cohorts."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .timing_v4_models import GRID, RECONSTRUCTION, crps_losses, losses, scores
from .timing_v4_research import DATA, KINDS, REPORT, keep, validate
from .tracking import Run, digest, verify, write_json
from .train import bootstrap


def main():
    root=Path.cwd();folder=root/REPORT
    dataset=json.loads((root/DATA/'manifest.json').read_text());protocol=json.loads((folder/'protocol.json').read_text())
    validate(root,protocol,dataset);summary=json.loads((folder/'summary.json').read_text())
    coverage=json.loads((folder/'coverage.json').read_text());rows=pd.read_parquet(root/DATA/'evidence.parquet')
    frames=[];forecasts={k:[] for k in KINDS};coverage_report={};group_calibration={}
    for fold in protocol['folds']:
        m=json.loads((folder/f"{fold['name']}.json").read_text());support={tuple(x) for x in m['support']}
        raw=rows[rows.season.isin(fold['assessment'])].copy();available=raw[raw.game_clock_seconds.notna()].copy()
        matched=available.loc[keep(available,support)].reset_index(drop=True)
        coverage_report[fold['name']]={'raw_records':len(raw),'observed_clock_labels':len(available),
                                       'matched_clock_labels':len(matched),'rule_zero_tries':int(raw.rule_zero.sum()),
                                       'unsupported_label_cells':int((~keep(available,support)).sum()),
                                       'unsupported_labeled_kickoffs':int((available.action.eq('kickoff')&~keep(available,support)).sum()),
                                       'by_action_event':{}}
        for (a,e),g in raw.groupby(['action','mechanism_event'],dropna=False):
            coverage_report[fold['name']]['by_action_event'][f'{a}|{e}']={
                'raw_observed_records':len(g),'available_clock_labels':int(g.game_clock_seconds.notna().sum()),
                'matched_assessment_labels':int((matched.action.eq(a)&matched.mechanism_event.eq(e)).sum()),
                'rule_zero':int(g.rule_zero.sum())}
        path=root/'experiments'/m['run_id'];assert verify(root,path)==[]
        group_calibration[fold['name']]={}
        with np.load(path/'predictions.npz') as saved:
            assert np.array_equal(saved['game'],matched.game_id.to_numpy(dtype=str))
            assert np.array_equal(saved['play'],matched.play_id.to_numpy())
            for kind in KINDS:
                p=saved[kind];forecasts[kind].append(p)
                group_calibration[fold['name']][kind]={}
                for a,indices in matched.groupby('action').indices.items():
                    group_calibration[fold['name']][kind][a]=scores(p[indices],matched.iloc[indices])
                for (a,e),indices in matched.groupby(['action','mechanism_event']).indices.items():
                    group_calibration[fold['name']][kind][f'{a}|{e}']=scores(p[indices],matched.iloc[indices])
        frames.append(matched)
    combined=pd.concat(frames,ignore_index=True);ps={k:np.concatenate(v) for k,v in forecasts.items()}
    uncertainty={};selected=summary['selected'];selected_nll=losses(ps[selected],combined.game_clock_seconds)
    selected_crps=crps_losses(ps[selected],combined.game_clock_seconds)
    for reference in ['action_empirical','mechanism_empirical']:
        ref_nll=losses(ps[reference],combined.game_clock_seconds);ref_crps=crps_losses(ps[reference],combined.game_clock_seconds)
        result={'nll':bootstrap(combined,selected_nll-ref_nll),'crps':bootstrap(combined,selected_crps-ref_crps),'by_action':{},'tails':{}}
        for action,indices in combined.groupby('action').indices.items():
            result['by_action'][action]={'rows':len(indices),
                                        'nll_delta':bootstrap(combined.iloc[indices],selected_nll[indices]-ref_nll[indices]),
                                        'crps_delta':bootstrap(combined.iloc[indices],selected_crps[indices]-ref_crps[indices])}
        for threshold in [0,10,20,40]:
            pmf=ps[selected]@RECONSTRUCTION;ref=ps[reference]@RECONSTRUCTION
            predicted=pmf[:,0] if threshold==0 else pmf[:,GRID>=threshold].sum(axis=1)
            other=ref[:,0] if threshold==0 else ref[:,GRID>=threshold].sum(axis=1)
            truth=(combined.game_clock_seconds.to_numpy()==0) if threshold==0 else combined.game_clock_seconds.to_numpy()>=threshold
            result['tails'][str(threshold)]=bootstrap(combined,np.square(predicted-truth)-np.square(other-truth))
        uncertainty[reference]=result
    write_json(folder/'uncertainty.json',uncertainty);write_json(folder/'group-calibration.json',group_calibration)
    write_json(folder/'evaluation-coverage.json',coverage_report)
    pooled={k:scores(p,combined) for k,p in ps.items()};write_json(folder/'pooled-calibration.json',pooled)
    audit_table=[]
    for year,c in coverage.items():
        u=c['utc_filter_audit'];clock=c['clock_filter_audit']
        audit_table.append(f"| {year} | {c['raw_records']:,} | {c['clock_observations']:,} | {c['rule_zero_tries']:,} | {c['utc_intervals']:,} | {u['positive_below_point25']} | {u['above40']} | {clock['above40']} | {clock['zero_non_kick']} |")
    model_table=[]
    for kind in KINDS:
        c=summary['metrics'][kind]
        model_table.append(f"| {kind} | {c['integer_nll']:.5f} | {c['crps_seconds']:.5f} |")
    nll_ci=uncertainty['mechanism_empirical']['nll']['game_bootstrap_95_ci'];crps_ci=uncertainty['mechanism_empirical']['crps']['game_bootstrap_95_ci']
    source_quality='''The [PBP dictionary](../chronology-v3/nflreadr-dictionary-pbp.csv) calls `time_of_day` a UTC time of play and `end_clock_time`
"game time at the end of a given play"; the actual latter values here are UTC
ISO timestamps. Neither field establishes exact snap/whistle semantics. The data
include a zero timestamp interval for a kickoff touchback (flight cannot take zero
elapsed time), a112.713-second interval for a four-yard run, and a72.470-second
interval for an incomplete pass whose observed stopped-clock difference is six
seconds. These are not interchangeable live-duration labels.

The old .25-second cutoff removes plausible fast kneels/spikes as well as dubious
near-zero records. The40-second UTC cutoff removes five records, but those records
are not established legitimate live tails; they demonstrate source uncertainty.
This study preserves every raw interval and the negative/zero/short/long flags,
rather than relabeling them as zero or silently winsorizing. **No elapsed-live-play
model is fitted.**'''
    text=f'''# Timing feasibility and bounded conditional clock models

**A conditional game-clock head is useful on the labeled, supported stop cohort;
a full game timing law is not identified.** Selected development head: **{selected}**.
Elapsed live-play duration and between-play/controller runoff remain unavailable.
No original v1/v2/v3 kernel, bundle, source snapshot or report is overwritten.
The [separate portfolio metadata](candidate.json) identifies the verified research artifact.

## Separate quantities and source semantics

{source_quality}

Game-clock labels instead use corrected NFL ordering and immediate next-row clock
readings only where rules guarantee a stopped clock: clean incompletions,
turnovers/scoring and qualified kicks. Penalized/offsetting/review/aborted/deleted/
no-play records, non-stop outcomes, invalid clocks and period boundaries are
excluded explicitly. Positive punt distance establishes crossing evidence. Both
readings must lie in0..900; the next reading must be positive, avoiding period-end
censoring. Nonnegative integer differences are retained, including two non-kick
zero readings at source clock resolution. They are not assertions of zero elapsed
live duration. Tries have deterministic zero **game-clock** consumption in a
separate branch; they are excluded from learned-head metrics.

No qualified pre-2025 observation exceeds40 seconds, so removing the old upper
clock cap does not reveal an observed long tail here. That is not proof that
longer plays are impossible. Tail probabilities beyond available observations are
smoothing/model assumptions, not validated tail identification. Censoring and
missingness may be informative; these are conditional observed-cohort models.

| Season | Raw records | Clock labels | Rule-zero tries | UTC pairs | UTC (0,.25) | UTC >40 | Clock >40 | Non-kick zero clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(audit_table)}

[All source/label coverage](coverage.json), [timestamp examples](timestamp_filter_examples.csv),
and the [separately registered manifest](dataset-manifest.json) retain source hashes,
label definitions, exclusions and per-action/outcome availability. The parent
corrected file contains2025 bytes in its provenance, but no2025 rows are read into
this study or used for modeling/selection.

## Declared chronological development

Train2021/calibrate2022/assess2023, then train 2021–2022/calibrate2023/assess2024.
Three heads: action-conditioned smoothed empirical distribution, mechanism-
conditioned hierarchical empirical distribution, and a small160-tree/7-leaf
LightGBM with action, generated mechanism, field geometry and physical kickoff
rule. A five-value earlier-calibration mixture with the mechanism prior is the
only calibration search. Both folds select full boosted weight. Seed42, one CPU
thread, no broad grid or assessment early stopping.

All heads are assessed on identical supported labels within each fold. Support
requires at least50 training and20 earlier-calibration labels per action/event
cell; kickoff rule regime must also have support. Thus the unseen2024 kickoff
regime is **not claimed as covered**. The two folds assess{len(combined):,} clock
labels; [evaluation coverage](evaluation-coverage.json) retains every unavailable
or excluded class count. Ordinary running-clock run/completion/sack outcomes have
no defensible clock-stop label and receive no timing prediction. Rare cells and
ambiguous mechanisms also remain unknown. The clock head does not fill the
separate intended-action/exposure denominator for a penalty hazard.

## Proper scores and calibration

The model is a distribution on integer seconds0..900: one-second bins through20,
then explicit wider tail bins with uniform integer mass inside each. Log loss is
the log probability of the observed integer second, including bin-width density.
CRPS is exact for this reconstructed forecast, in seconds. These are **conditional
timing-head scores**, not full-game joint-transition scores or elapsed-live scores.

| Head | Integer-second NLL ↓ | CRPS seconds ↓ |
| --- | ---: | ---: |
{chr(10).join(model_table)}

Selected minus mechanism-empirical NLL:{uncertainty['mechanism_empirical']['nll']['mean']:+.5f}
[{nll_ci[0]:+.5f},{nll_ci[1]:+.5f}]. CRPS change:
{uncertainty['mechanism_empirical']['crps']['mean']:+.5f}
[{crps_ci[0]:+.5f},{crps_ci[1]:+.5f}]. Intervals use2,000 paired game-cluster
resamples and do not adjust for model selection. Both folds improve both scores
and pass the fixed tail guard. The declared rule retains a simpler empirical head
unless stronger improvement clears these checks.

[Fold2023](assess_2023.json), [fold2024](assess_2024.json),
[per-action/outcome calibration](group-calibration.json),
[pooled calibration](pooled-calibration.json) and [clustered uncertainty](uncertainty.json)
record per-group scores, tail Brier/count checks, randomized PIT deciles and
interval coverage. Discrete interval coverage is compared with the forecast's
own implied coverage, not assumed equal to the nominal level when point masses
make that impossible. No examples above40 establish calibration in that tail.

## Generative interface and identification boundary

The separate portfolio first samples the physical mechanism with the preserved
corrected-v3 kernel; then it draws conditional clock consumption. Callers supply
only the original pre-snap input allowlist. Teacher-forced observed outcomes are
used for head training/evaluation only, never required pre-snap at inference.
The mechanism source game/play is **not** the source of the new timing draw;
separate timing-model provenance is attached to each result.

The portfolio returns `game_clock_seconds=None` for unsupported cells, unseen
kickoff regimes, missing mechanism-quality evidence, unresolved outcomes and
unverified punt crossings. It never falls back to UTC intervals for game clock.
`live_seconds`, `elapsed_live_seconds` and `between_play_runoff` remain `None`.
A separately named unvalidated UTC proxy may be exposed for inspection. Tries
return game-clock zero through their rule branch. The MDP must supply external
clock/period rules and controller runoff; it must not silently substitute zero
for missing timing.

The saved head trains through2022, calibrates on2023 and is retrospectively
assessed on2024. No new untouched test exists, no2025 score is computed, and this
is a research artifact, not an automatic deployment. Even supported labels do not
prove transport to an arbitrary counterfactual play-calling policy or unobserved
field/rule combinations.

Exact data/code/configuration/seeds/folds, fitted heads, forecasts, failed/negative
outcomes and diagnostics are recorded in the existing tracker. [The protocol](protocol.json)
was committed before fitting. A cache-metadata normalization fix was repeated;
it reproduces identical scores and completed runs now replay without refitting.
A script-only wrapper serialization failure was recorded as a failed artifact; the
replacement uses a stable import path and passes a fresh-process load/sample check.
'''
    for a,b in [('a112.713','a 112.713'),('a72.470','a 72.470'),('The40','The 40'),('in0..900','in 0..900'),('exceeds40','exceeds 40'),('contains2025','contains 2025'),('no2025','no 2025'),('Train2021','Train 2021'),('calibrate2022','calibrate 2022'),('assess2023','assess 2023'),('calibrate2023','calibrate 2023'),('assess2024','assess 2024'),('small160','small 160'),('Seed42','Seed 42'),('least50','least 50'),('and20','and 20'),('unseen2024','unseen 2024'),('assess24','assess 24'),('seconds0','seconds 0'),('through20','through 20'),('NLL:','NLL: '),('use2,000','use 2,000'),('Fold2023','Fold 2023'),('fold2024','fold 2024'),('above40','above 40'),('through2022','through 2022'),('on2023','on 2023'),('on2024','on 2024')]:text=text.replace(a,b)
    (folder/'results.md').write_text(text)
    chart=[]
    for kind in KINDS[:-1]:
        m=summary['metrics'][kind];scale=m['integer_nll']/summary['metrics']['action_empirical']['integer_nll']*100
        chart.append(f'<div class="row"><span>{kind}</span><div class="track"><div style="width:{scale:.2f}%" class="bar"></div></div><b>{m["integer_nll"]:.4f}</b></div>')
    document=f'''<!doctype html><html><head><style>:root{{font-family:var(--font-sans)}}h3{{font-size:16px}}
p{{font-size:13px;line-height:1.5;color:var(--muted-foreground)}}.row{{display:flex;align-items:center;gap:10px;margin:14px 0;font-size:12px}}
.row span{{width:175px;flex-shrink:0}}.track{{width:350px;max-width:44vw;flex:0 1 350px}}.bar{{height:20px;background:var(--chart-1);border-radius:3px}}
</style></head><body><h3>Conditional clock timing · retrospective2023–2024</h3><p>{len(combined):,} matched uncensored rule-stop labels. Integer-second log loss; lower is better. Bars start at zero.</p>{''.join(chart)}
<p>Selected CRPS:{summary['metrics'][selected]['crps_seconds']:.4f} seconds. Versus mechanism prior: NLL change{uncertainty['mechanism_empirical']['nll']['mean']:+.4f}, 95% game-bootstrap CI[{nll_ci[0]:+.4f},{nll_ci[1]:+.4f}].</p>
<p>Live elapsed duration is not identified. Ordinary run/completion clocks, controller runoff, sparse cells and the unseen2024 kickoff regime are not supplied by this head. Rule-zero tries stay separate. No2025 evaluation; existing artifacts preserved.</p>
</body></html>'''
    for a,b in [('retrospective2023','retrospective 2023'),('CRPS:','CRPS: '),('change-','change −'),('CI[','CI ['),('unseen2024','unseen 2024'),('No2025','No 2025')]:document=document.replace(a,b)
    (folder/'comparison.html').write_text(document)
    with Run(root,name='timing_v4_calibration_report',dataset=dataset,
             config={'protocol_sha256':digest(folder/'protocol.json'),'reporter_sha256':digest(Path(__file__)),
                     'seed':42,'bootstrap_resamples':2000},splits={'folds':protocol['folds']},features=protocol['features']) as run:
        for name in ['results.md','uncertainty.json','group-calibration.json','pooled-calibration.json','evaluation-coverage.json','comparison.html']:
            shutil.copyfile(folder/name,run.path/name);run.artifact(run.path/name)
        run.log_metrics({'selected':selected,'integer_nll':summary['metrics'][selected]['integer_nll'],
                         'crps_seconds':summary['metrics'][selected]['crps_seconds'],
                         'elapsed_live_model':None,'controller_runoff_model':None})
    validate(root,protocol,dataset);print('Timing report complete; validated cohort only, live duration unidentified.')


if __name__=='__main__':main()
