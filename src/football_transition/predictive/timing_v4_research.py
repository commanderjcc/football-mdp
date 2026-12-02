"""Bounded, separately scored timing heads on pre-2025 uncensored stop cohorts."""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .chronology_research import FOLDS
from .timing_v4_data import LABEL_DEFINITION
from .timing_v4_models import (
    FEATURES,
    HIGH,
    LOW,
    TimingDistribution,
    crps_losses,
    losses,
    scores,
    support_key,
)
from .tracking import Run, canonical, digest, verify, write_json
from .train import bootstrap

REPORT = Path('reports/timing-v4')
DATA = Path('data/processed/timing-v4')
KINDS = ['action_empirical','mechanism_empirical','geometry_boost','calibrated_geometry']


def preserved(root):
    files = [p for p in (root/'reports').rglob('*') if p.is_file() and 'timing-v4' not in p.relative_to(root/'reports').parts]
    files += [p for p in (root/'artifacts').glob('*') if p.is_file()]
    for directory in ['data/processed','data/processed/chronology-v3']:
        files += [p for p in (root/directory).glob('*') if p.is_file()]
    old_ids = {json.loads((root/p/'manifest.json').read_text())['dataset_id']
               for p in [Path('data/processed'),Path('data/processed/chronology-v3')]}
    for path in (root/'experiments').glob('*/run.json'):
        m=json.loads(path.read_text())
        if m['dataset']['dataset_id'] in old_ids:
            files += [path,path.parent/'source.zip']+[path.parent/n for n in m['artifacts']]
    return {str(p.relative_to(root)):digest(p) for p in sorted(set(files)) if p.is_file()}


def implementation():
    folder=Path(__file__).parent
    return {name:digest(folder/name) for name in ['timing_v4_data.py','timing_v4_models.py','chronology.py']}


def declare(root,dataset):
    return {'version':4,'declared_at':datetime.now(UTC).isoformat(),'folds':FOLDS,'seed':42,'cpu_threads':1,
            'dataset_id':dataset['dataset_id'],'implementation':implementation(),'label_definitions':LABEL_DEFINITION,
            'features':FEATURES,'cohort':'clean, uncensored, rule-guaranteed stopped-clock observations only',
            'support':{'train_labels_per_action_event':50,'calibration_labels_per_action_event':20,
                       'kickoff_rule_regime_must_be_seen':True},
            'kinds':KINDS,'bins':{'integer_lower':LOW.tolist(),'integer_upper':HIGH.tolist(),
                                 'within_bin':'uniform discrete integer-second probability'},
            'parameters':{'dirichlet_per_bin':.1,'mechanism_action_prior_pseudoplays':100,
                          'boosted':{'n_estimators':160,'num_leaves':7,'min_child_samples':100,'reg_lambda':30,
                                     'learning_rate':.04,'n_jobs':1},'boost_prior_mix':.02,
                          'calibration_alpha_grid':[0,.25,.5,.75,1]},
            'scores':['integer-second NLL','exact CRPS of the reconstructed integer distribution',
                      'fixed tail Brier','discrete interval observed versus forecast-implied coverage','randomized PIT'],
            'promotion':'Prefer mechanism empirical only if NLL improves both folds and pooled upper95CI<0 '
                        'and CRPS improves both folds versus action empirical. Prefer geometry alternatives '
                        'only if upper95CI<-.005 and both-fold NLL/CRPS improve over mechanism empirical, '
                        'with no>10% tail Brier worsening where>=50 events. Otherwise keep the simpler head.',
            'boundaries':['UTC intervals are audited, not treated as elapsed live truth and not modeled.',
                          'Ordinary runs/completions are not assigned between-row game-clock labels.',
                          'Unavailable durations remain unknown; unsupported action/outcome cells fail closed.',
                          'Rule-zero tries are a separate deterministic branch, outside learned-head scores.',
                          'Outcome is generated before timing; no caller-supplied post-snap outcome is required.',
                          'Clean/uncensored selection may be informative; scores do not identify a full action timing law.',
                          'No2025 rows read or modeled. These are retrospective development folds, not a new untouched test.',
                          'Timing does not identify the separate intended-action penalty/exposure denominator.'],
            'preserved':preserved(root)}


def validate(root,p,dataset):
    if p['dataset_id']!=dataset['dataset_id'] or p['implementation']!=implementation() or p['folds']!=FOLDS:
        raise ValueError('Declared timing source/data/folds changed')
    for name,sha in p['preserved'].items():
        if digest(root/name)!=sha:
            raise ValueError(f'Protected historical artifact changed: {name}')


def supported(train,calibration):
    from collections import Counter
    a=Counter(support_key(a,e,r) for a,e,r in zip(train.action,train.mechanism_event,train.kickoff_touchback_spot,strict=True))
    b=Counter(support_key(a,e,r) for a,e,r in zip(calibration.action,calibration.mechanism_event,calibration.kickoff_touchback_spot,strict=True))
    return sorted([key for key,n in a.items() if n>=50 and b.get(key,0)>=20],key=str)


def keep(frame,support):
    return np.array([support_key(a,e,r) in support for a,e,r in zip(frame.action,frame.mechanism_event,frame.kickoff_touchback_spot,strict=True)])


def fold_run(root,dataset,p,fold,all_rows):
    clean=all_rows[all_rows.game_clock_seconds.notna()].copy()
    clean['yardline_100']=clean.actor_yardline_100
    train=clean[clean.season.isin(fold['train'])].reset_index(drop=True)
    calibration=clean[clean.season.isin(fold['calibration'])].reset_index(drop=True)
    assessment=clean[clean.season.isin(fold['assessment'])].reset_index(drop=True)
    support=supported(train,calibration)
    cal=calibration.loc[keep(calibration,set(support))].reset_index(drop=True)
    assess=assessment.loc[keep(assessment,set(support))].reset_index(drop=True)
    cfg={'protocol_sha256':digest(root/REPORT/'protocol.json'),'runner_sha256':digest(Path(__file__)),
         'seed':42,'features':FEATURES,'support':support}
    name=f"timing_v4_{fold['name']}"
    for path in sorted((root/'experiments').glob('*/run.json'),reverse=True):
        m=json.loads(path.read_text())
        if m['name']==name and m['status']=='completed' and canonical(m['config'])==canonical(cfg) and m['dataset']['dataset_id']==dataset['dataset_id']:
            assert verify(root,path.parent)==[]
            output=json.loads((path.parent/'assessment.json').read_text())
            with np.load(path.parent/'predictions.npz') as saved:
                assert np.array_equal(saved['game'],assess.game_id.to_numpy(dtype=str))
                assert np.array_equal(saved['play'],assess.play_id.to_numpy())
                predictions={k:saved[k] for k in KINDS}
            print('Reused',name,flush=True)
            return output,predictions,assess
    with Run(root,name=name,dataset=dataset,config=cfg,splits=fold,features=FEATURES) as run:
        print('Timing fold',fold['name'],'train',len(train),'calibration',len(cal),'assessment',len(assess),flush=True)
        models={};cal_p={};predictions={};start=time.monotonic()
        for kind in KINDS[:-1]:
            models[kind]=TimingDistribution(kind).fit(train)
            cal_p[kind]=models[kind].predict(cal)
            predictions[kind]=models[kind].predict(assess)
        values=[]
        for alpha in [0,.25,.5,.75,1]:
            prob=alpha*cal_p['geometry_boost']+(1-alpha)*cal_p['mechanism_empirical']
            values.append((float(losses(prob,cal.game_clock_seconds).mean()),alpha))
        _,alpha=min(values)
        predictions['calibrated_geometry']=alpha*predictions['geometry_boost']+(1-alpha)*predictions['mechanism_empirical']
        output={'fold':fold,'run_id':run.manifest['run_id'],'support':support,'alpha':alpha,
                'train_label_rows':len(train),'calibration_all_label_rows':len(calibration),
                'calibration_common_rows':len(cal),'assessment_all_label_rows':len(assessment),
                'assessment_common_rows':len(assess),'assessment_unsupported_label_rows':len(assessment)-len(assess),
                'metrics':{},'paired':{},'calibration_grid':[{'nll':x,'alpha':a} for x,a in values]}
        base_nll=losses(predictions['action_empirical'],assess.game_clock_seconds)
        base_crps=crps_losses(predictions['action_empirical'],assess.game_clock_seconds)
        for kind,prob in predictions.items():
            assert np.allclose(prob.sum(axis=1),1)
            output['metrics'][kind]=scores(prob,assess)
            output['paired'][kind]={'integer_nll':bootstrap(assess,losses(prob,assess.game_clock_seconds)-base_nll),
                                     'crps_seconds':bootstrap(assess,crps_losses(prob,assess.game_clock_seconds)-base_crps)}
            print(fold['name'],kind,output['metrics'][kind]['integer_nll'],output['metrics'][kind]['crps_seconds'],flush=True)
        for kind in ['geometry_boost','calibrated_geometry']:
            output['paired'][kind+'_versus_mechanism']={
                'integer_nll':bootstrap(assess,losses(predictions[kind],assess.game_clock_seconds)-losses(predictions['mechanism_empirical'],assess.game_clock_seconds)),
                'crps_seconds':bootstrap(assess,crps_losses(predictions[kind],assess.game_clock_seconds)-crps_losses(predictions['mechanism_empirical'],assess.game_clock_seconds))}
        np.savez_compressed(run.path/'predictions.npz',**predictions,game=assess.game_id.to_numpy(dtype=str),play=assess.play_id.to_numpy(),truth=assess.game_clock_seconds.to_numpy())
        joblib.dump(models,run.path/'models.joblib',compress=3)
        write_json(run.path/'assessment.json',output)
        for name in ['predictions.npz','models.joblib','assessment.json']:
            run.artifact(run.path/name)
        run.log_metrics({'assessment':output,'wall_seconds':time.monotonic()-start})
        write_json(root/REPORT/f"{fold['name']}.json",output)
        return output,predictions,assess


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['declare','run']);args=parser.parse_args()
    root=Path.cwd();folder=root/REPORT;dataset=json.loads((root/DATA/'manifest.json').read_text())
    if args.stage=='declare':
        if (folder/'protocol.json').exists():raise FileExistsError('Timing protocol already declared')
        write_json(folder/'protocol.json',declare(root,dataset));return
    p=json.loads((folder/'protocol.json').read_text());validate(root,p,dataset)
    for f in dataset['files']:
        assert digest(root/f['path'])==f['sha256']
    rows=pd.read_parquet(root/DATA/'evidence.parquet');assert rows.season.max()<2025
    outputs=[];predictions=[];frames=[]
    for fold in FOLDS:
        o,q,f=fold_run(root,dataset,p,fold,rows);outputs.append(o);predictions.append(q);frames.append(f)
    combined=pd.concat(frames,ignore_index=True)
    results={};delta={}
    for kind in KINDS:
        nll=np.concatenate([losses(q[kind],f.game_clock_seconds) for q,f in zip(predictions,frames,strict=True)])
        crps=np.concatenate([crps_losses(q[kind],f.game_clock_seconds) for q,f in zip(predictions,frames,strict=True)])
        results[kind]={'integer_nll':float(nll.mean()),'crps_seconds':float(crps.mean())}
        delta[kind]=(nll,crps)
    chosen='action_empirical'
    for kind,reference in [('mechanism_empirical','action_empirical'),('geometry_boost','mechanism_empirical'),('calibrated_geometry','mechanism_empirical')]:
        ci=bootstrap(combined,delta[kind][0]-delta[reference][0]);cc=bootstrap(combined,delta[kind][1]-delta[reference][1])
        bound=0 if kind=='mechanism_empirical' else -.005
        guards=[]
        for o in outputs:
            for threshold,value in o['metrics'][kind]['tails'].items():
                ref=o['metrics'][reference]['tails'][threshold]
                if value['observed']>=50 and value['brier']>1.1*ref['brier']:guards.append((o['fold']['name'],threshold))
        passed=(ci['game_bootstrap_95_ci'][1]<bound and
                all(o['metrics'][kind]['integer_nll']<o['metrics'][reference]['integer_nll'] and
                    o['metrics'][kind]['crps_seconds']<=o['metrics'][reference]['crps_seconds'] for o in outputs) and not guards)
        results[kind].update(reference=reference,nll_delta=ci,crps_delta=cc,guard_failures=guards,passes=passed)
        if passed and (chosen=='action_empirical' or results[kind]['integer_nll']<results[chosen]['integer_nll']):chosen=kind
    summary={'dataset_id':dataset['dataset_id'],'protocol':p,'selected':chosen,'rows':len(combined),
             'metrics':results,'evidence':'retrospective observed uncensored stop-cohort timing; no2025 evaluation',
             'live_duration_model':None,'between_play_runoff_model':None,'penalty_hazard_model':None}
    write_json(folder/'summary.json',summary);validate(root,p,dataset);print('Selected timing head:',chosen,flush=True)


if __name__=='__main__':main()
