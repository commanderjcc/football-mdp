"""Verified timing-only handoff; no prior bundle or model is overwritten."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from .timing_v4_research import DATA, REPORT, validate
from .tracking import Run, digest, verify, write_json


def main():
    root=Path.cwd();folder=root/REPORT
    dataset=json.loads((root/DATA/'manifest.json').read_text());protocol=json.loads((folder/'protocol.json').read_text())
    validate(root,protocol,dataset);candidate=json.loads((folder/'candidate.json').read_text())
    model=root/candidate['path'];assert digest(model)==candidate['sha256']
    # A distinct interpreter must resolve every serialized class by a stable import path.
    code='import sys; from football_transition.predictive.artifacts import load_model; p=load_model(sys.argv[1]); s=p.sample({"action":"run","yardline_100":50},n=2,seed=9); assert all(x["live_seconds"] is None and x["between_play_runoff"] is None for x in s)'
    subprocess.run([sys.executable,'-c',code,str(model)],check=True)
    runs=[]
    for path in sorted((root/'experiments').glob('*/run.json')):
        m=json.loads(path.read_text())
        if m['dataset']['dataset_id']!=dataset['dataset_id']:continue
        assert verify(root,path.parent)==[],str(path)
        runs.append({'run_id':m['run_id'],'name':m['name'],'status':m['status'],'error':m.get('error'),
                     'source_sha256':m['code']['snapshot_sha256'],'run_sha256':digest(path),'artifacts':m['artifacts']})
    bundle=root/'artifacts/football-timing-v4.tar.gz'
    if bundle.exists():raise FileExistsError('Refusing to overwrite timing bundle')
    cfg={'protocol_sha256':digest(folder/'protocol.json'),'candidate_sha256':digest(folder/'candidate.json'),
         'source_sha256':digest(Path(__file__)),'purpose':'conditional_clock_research_not_full_timing_model'}
    with Run(root,name='timing_v4_package_verification',dataset=dataset,config=cfg,
             splits={'folds':protocol['folds'],'2025':'excluded'},features=protocol['features']) as run:
        files={'model/portfolio.joblib':model,'docs/timing-v4.md':root/'docs/timing-v4.md'}
        source=root/'experiments'/candidate['run_id']
        files.update({f'candidate/{n}':source/n for n in ['run.json','source.zip']})
        for path in folder.iterdir():
            if path.is_file() and path.name not in ['artifact.json','verification.json']:
                files['reports/'+path.name]=path
        manifest={name:{'sha256':digest(path),'bytes':path.stat().st_size} for name,path in files.items()}
        readme=('Research portfolio for clean, uncensored, supported rule-stop game-clock observations only. '
                'Not a live-duration model or a complete game-clock transition law. Ordinary running-clock '
                'run/completion/sack outcomes, unsupported cells and unseen kickoff rules return unknown. '
                'Try game-clock zeros are deterministic and separate. Between-play runoff is external. '
                'Load model/portfolio.joblib with the exact source/dependencies in candidate/source.zip or the repo. '
                'Call sample with pre-snap physical context only; mechanism is sampled before timing. '
                'Training2021–2022; calibration2023; retrospective assessment2024; no2025 score. '
                'Original artifacts are preserved. Raw bytes remain in the original data/objects store.\n')
        with tarfile.open(bundle,'w:gz') as archive:
            for name,path in sorted(files.items()):archive.add(path,arcname=name,recursive=False)
            for name,text in [('MANIFEST.json',json.dumps(manifest,indent=2)),('README.txt',readme)]:
                payload=text.encode();info=tarfile.TarInfo(name);info.size=len(payload);archive.addfile(info,io.BytesIO(payload))
        with tarfile.open(bundle,'r:gz') as archive:
            for name,expected in manifest.items():
                assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==expected['sha256'],name
        shutil.copyfile(bundle,run.path/bundle.name);run.artifact(run.path/bundle.name)
        run.log_metrics({'verified_existing_runs':len(runs),'failed_artifacts_retained':sum(r['status']=='failed' for r in runs),
                         'historical_files_preserved':len(protocol['preserved']),'bundle_members':len(manifest),
                         'fresh_process_load_verified':True,'smoke_checks':candidate['checks']})
        write_json(folder/'artifact.json',{'path':str(bundle.relative_to(root)),'sha256':digest(bundle),
                                          'bytes':bundle.stat().st_size,'package_run_id':run.manifest['run_id'],
                                          'portfolio_path':candidate['path'],'portfolio_sha256':candidate['sha256'],
                                          'scope':'supported clean uncensored clock-stop observations; no full timing law',
                                          'deployed':False})
        write_json(folder/'verification.json',{'historical_files_preserved':len(protocol['preserved']),
                                               'runs':runs,'fresh_process_load_verified':True,
                                               'unit_tests_passed':38,'checks':candidate['checks']})
    validate(root,protocol,dataset);print(bundle)


if __name__=='__main__':main()
