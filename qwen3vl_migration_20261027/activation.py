"""Export verified smoke certificates; activate only after all four real smokes."""
import argparse
import json
from pathlib import Path
import time

from artifacts import require,sha,write_new,digest
from controller import VARIANTS,SOURCES,completed
from readiness import verify


def compatibility(ready):
    code=Path(ready['code']);model=Path(ready['root'])/'model/Qwen3-VL-8B-Instruct'
    prep=Path(ready['prepared']);manifest=json.loads((prep/'manifest.json').read_text())
    return dict(code={p.name:sha(p) for p in sorted(code.glob('*.py'))},request=sha(code/'request.json'),
                model={p.name:ready['files'][str(p)] for p in model.iterdir() if p.is_file()},
                evaluation_files=manifest['files'],versions=ready['versions'])


def certify(readiness,job,output):
    ready=verify(readiness);job=Path(job)
    success=json.loads((job/'success.json').read_text())
    require(success['passed'] and success['kind']=='smoke' and success['source']=='chartqa','Not completed canonical smoke')
    variant=success['variant'];require(variant in VARIANTS,'Unknown smoke variant')
    for p,h in success['phases'].items():
        require(completed(job/'phases'/p) and sha(job/'phases'/p/'.done')==h,'Smoke phase differs')
    prune=json.loads((job/'phases/prune/pruning.json').read_text())
    accepted=json.loads((job/'phases/accept/acceptance.json').read_text())
    replay=json.loads((job/'phases/prune/native_replay.json').read_text())
    require(replay['passed'] and replay['exact_equal'] and replay['layers']==36,'Real native replay failed')
    require(prune['samples']==1 and accepted['passed'] and accepted['tensors']==750 and accepted['targets']==252 and accepted['protected']==498,
            'Real saved-weight acceptance incomplete')
    require(accepted['tensor_hashes']==prune['tensor_hashes'],'Accept/prune hashes differ')
    for name,h in accepted['checkpoint_files'].items():require(sha(job/'checkpoint'/name)==h,'Smoke weights changed')
    evaluation={}
    for source in SOURCES:
        phase=job/'phases'/('eval_'+source)
        generation=json.loads((phase/'generation/generation.json').read_text())
        score=json.loads((job/'phases'/('score_'+source)/'scored/result.json').read_text())
        for f in ('reload.json','post_eval_hash.json'):
            x=json.loads((phase/f).read_text());require(x['passed'] and x['reloaded_tensors']==750,'Missing actual GPU reload/hash')
        require(generation['passed'] and generation['smoke'] and generation['count']==1 and generation['limit']==1,'Not real limit1 generation')
        require(generation['all_tensor_hashes']==accepted['tensor_hashes'],'Post-generation hashes differ')
        require(score['smoke'] and score['count']==1 and score['limit']==1 and score['response_sha256']==generation['response_sha256'],'Smoke scoring mismatch')
        evaluation[source]=dict(generation=generation,score=score)
    files={str(p.relative_to(job)):sha(p) for p in job.rglob('*.json')}
    write_new(output,dict(status='verified_real_GPU_smoke',variant=variant,host_root=ready['root'],job=str(job),
        compatibility=compatibility(ready),readiness_sha256=sha(readiness),completed=time.time(),
        acceptance=accepted,native_replay=replay,evaluation=evaluation,evidence_hashes=files))


def activate(readiness,certificates,output):
    ready=verify(readiness);expected=compatibility(ready)
    evidence={};smokes={}
    for path in certificates:
        x=json.loads(Path(path).read_text());variant=x['variant']
        require(x['status']=='verified_real_GPU_smoke' and variant in VARIANTS and variant not in smokes,'Invalid/duplicate smoke certificate')
        require(x['compatibility']==expected,'Smoke code/model/data/environment differ from local readiness')
        require(set(x['evaluation'])==set(SOURCES),'Missing benchmark smoke')
        require(x['acceptance']['tensors']==750 and x['acceptance']['targets']==252 and x['acceptance']['protected']==498,'Wrong accepted tensor scope')
        evidence[str(Path(path).resolve())]=sha(path);smokes[variant]=dict(path=str(Path(path).resolve()),sha256=sha(path),job=x['job'])
    require(set(smokes)==set(VARIANTS),'All four independent real GPU smokes required')
    require(ready['formal_launch_authorized'],'No formal launch authorization')
    write_new(output,dict(status='active',time=time.time(),readiness_sha256=sha(readiness),
                         smoke_certificates=smokes,evidence_files=evidence,compatibility=expected))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['certify','activate']);p.add_argument('--readiness',required=True)
    p.add_argument('--job');p.add_argument('--certificates',nargs='*');p.add_argument('--output',required=True);a=p.parse_args()
    if a.mode=='certify':certify(a.readiness,a.job,a.output)
    else:activate(a.readiness,a.certificates,a.output)
