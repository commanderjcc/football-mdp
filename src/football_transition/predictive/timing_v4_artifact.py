"""Replay and package a separate conditional clock research portfolio, preserving v3."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .artifacts import load_model
from .timing_v4_models import losses
from .timing_v4_portfolio import TimingPortfolio
from .timing_v4_research import DATA, REPORT, keep, validate
from .tracking import Run, digest, verify, write_json


def main():
    root=Path.cwd();folder=root/REPORT
    dataset=json.loads((root/DATA/'manifest.json').read_text());protocol=json.loads((folder/'protocol.json').read_text())
    validate(root,protocol,dataset)
    summary=json.loads((folder/'summary.json').read_text())
    fold=protocol['folds'][-1];assessment=json.loads((folder/f"{fold['name']}.json").read_text())
    run_path=root/'experiments'/assessment['run_id'];assert verify(root,run_path)==[]
    models=load_model(run_path/'models.joblib');selected=summary['selected']
    model=models['geometry_boost'] if selected=='calibrated_geometry' else models[selected]
    reference=models['mechanism_empirical']
    alpha=assessment['alpha'] if selected=='calibrated_geometry' else 1.
    rows=pd.read_parquet(root/DATA/'evidence.parquet');assert rows.season.max()<2025
    support=[tuple(x) for x in assessment['support']]
    target=rows[rows.season.isin(fold['assessment'])&rows.game_clock_seconds.notna()].copy()
    target=target.loc[keep(target,set(support))].reset_index(drop=True);target['yardline_100']=target.actor_yardline_100
    prediction=alpha*model.predict(target)+(1-alpha)*reference.predict(target)
    actual=float(losses(prediction,target.game_clock_seconds).mean());expected=assessment['metrics'][selected]['integer_nll']
    assert np.isclose(actual,expected,atol=1e-8),(actual,expected)
    mechanism_meta=json.loads((root/'reports/chronology-v3/candidate.json').read_text())
    mechanism_path=root/mechanism_meta['kernel_path'];assert digest(mechanism_path)==mechanism_meta['kernel_sha256']
    mechanism=load_model(mechanism_path)
    quality=rows[rows.season.isin(fold['train'])].copy()
    portfolio=TimingPortfolio(mechanism,model,reference,alpha,support,quality)
    portfolio.provenance={'timing_dataset_id':dataset['dataset_id'],'timing_head_kind':selected,
                          'timing_fold_run_id':assessment['run_id'],'training_seasons':fold['train'],
                          'calibration_seasons':fold['calibration'],'scope':'clean uncensored supported rule-stop cohort',
                          'elapsed_live_duration_identified':False,'between_play_runoff_modeled':False}
    checks={'samples':0,'supported_clock_draws':0,'unsupported_clock_draws':0,'zero_try_draws':0}
    for action in ['run','dropback','punt','field_goal','kickoff','extra_point','two_point_run','two_point_pass','kneel','spike']:
        for result in portfolio.sample({'action':action,'yardline_100':50,'kickoff_touchback_spot':25},n=30,seed=42):
            assert result['live_seconds'] is None and result['elapsed_live_seconds'] is None and result['between_play_runoff'] is None
            value=result['game_clock_seconds'];assert value is None or 0<=value<=900
            if action in ['extra_point','two_point_run','two_point_pass']:
                assert value==0 and result['game_clock_seconds_kind']=='rule_zero_try';checks['zero_try_draws']+=1
            elif value is None:checks['unsupported_clock_draws']+=1
            else:checks['supported_clock_draws']+=1
            checks['samples']+=1
    for result in portfolio.sample({'action':'kickoff','yardline_100':65,'kickoff_touchback_spot':30},n=10,seed=9):
        assert result['game_clock_seconds'] is None
    checks['unseen_rule_rejection_checks']=10
    checks['caller_outcome_rejection_checked']=True
    try:portfolio.sample({'action':'run','yardline_100':50,'mechanism_event':'incomplete'})
    except ValueError:pass
    else:raise AssertionError('Post-snap caller input accepted')
    cfg={'protocol_sha256':digest(folder/'protocol.json'),'selected':selected,'alpha':alpha,'timing_fold_run':assessment['run_id'],
         'mechanism_run':mechanism_meta['run_id'],'source_sha256':digest(Path(__file__)),'seed':42}
    with Run(root,name='timing_v4_portfolio_replay',dataset=dataset,config=cfg,splits=fold,features=protocol['features']) as run:
        path=run.path/'portfolio.joblib';joblib.dump(portfolio,path,compress=3);run.artifact(path)
        run.log_metrics({'assessment_integer_nll_replay':actual,'checks':checks})
        write_json(folder/'candidate.json',{'run_id':run.manifest['run_id'],'path':str(path.relative_to(root)),
                                          'sha256':digest(path),'selected':selected,'alpha':alpha,
                                          'provenance':portfolio.provenance,'assessment_replay_integer_nll':actual,
                                          'checks':checks,'deployed':False,'full_timing_law_identified':False,
                                          'penalty_hazard_model':None,'unseen_2024_kickoff_rule_supported':False})
    validate(root,protocol,dataset);print(path)


if __name__=='__main__':main()
