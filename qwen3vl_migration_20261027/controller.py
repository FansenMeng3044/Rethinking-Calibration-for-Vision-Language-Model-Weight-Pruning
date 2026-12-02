"""Fail-closed single-job controller. No scheduler, no hidden retries or deletes.

Assignments are made once on112 and copied byte-for-byte to the assigned host
by the local dispatcher after checking BOTH hosts. This process never reassigns.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

from artifacts import require,sha,write_new,digest
from readiness import verify

SOURCES=('mmbench','mmmu','okvqa','chartqa')
VARIANTS=('atv_joint','tamp_joint','separate_atv','separate_tamp')
WEIGHT_BYTES=17534247392
MASK_BYTES=868220928
WRITE_BYTES=WEIGHT_BYTES+MASK_BYTES
# save_pretrained writes final shards directly; no second full weight copy.
# Masks are already included in WRITE_BYTES. Two GiB covers this job's bounded
# JSON/log/scoring artifacts, not a fixed free-space reserve.
TEMP_BYTES=2*1024**3
QWEN2_ACTIVE_WRITE_ALLOWANCE=16582831200+26*1024**3


def job_id(kind,source,variant):
    require(kind in ('smoke','formal','dense') and source in SOURCES,'Invalid job')
    if kind=='dense':
        require(variant=='dense','Dense variant required');return 'qwen3-vl-8b-dense_fourbench_v1'
    require(variant in VARIANTS,'Invalid variant')
    require(kind!='smoke' or source=='chartqa','Four canonical smoke variants use ChartQA')
    return f'qwen3-vl-8b-{variant}_calib-{source}_n{1 if kind=="smoke" else 128}_seed42_ar50_v1'


def snapshot():
    def query(kind,fields):return subprocess.check_output(['nvidia-smi','--query-'+kind+'='+fields,
        '--format=csv,noheader,nounits'],text=True,timeout=20).strip().splitlines()
    cards={}
    for row in query('gpu','index,uuid,name,memory.total,memory.used'):
        index,uuid,name,total,used=[x.strip() for x in row.split(',')]
        cards[uuid]=dict(index=int(index),name=name,total_mib=int(total),used_mib=int(used),pids=[])
    for row in query('compute-apps','gpu_uuid,pid'):
        if row.strip():
            uuid,pid=[x.strip() for x in row.split(',')];cards[uuid]['pids'].append(int(pid))
    return dict(time=time.time(),cards=cards)


def idle(snap,uuid):
    require(uuid in snap['cards'],'Unknown GPU UUID')
    c=snap['cards'][uuid]
    require(not c['pids'] and c['used_mib']<256,'GPU not safely idle')
    require('A100' in c['name'] and c['total_mib']>=40000,'Unvalidated GPU model/capacity')


def completed(phase):
    done=Path(phase)/'.done'
    if not done.exists():return False
    value=json.loads(done.read_text())
    require(json.loads((Path(phase)/'exit.json').read_text())['exit_code']==0,'Nonzero completed phase')
    for name,h in value['artifacts'].items():require(sha(Path(phase)/name)==h,'Completed phase changed')
    return True


def budget(root,run,host,assignment):
    # No fixed free-space reserve. Budget actual unaccepted assigned writes and
    # a concrete per-active-worker temporary allowance, including other Qwen2
    # processes. Partial weights are conservatively counted again, not ignored.
    outstanding=[]
    for p in (run/'assignments').glob('*.json'):
        a=json.loads(p.read_text())
        if a['host']!=host or a['kind']=='dense':continue
        if not completed(run/'jobs'/a['job_id']/'phases/accept'):outstanding.append(a['job_id'])
    workers=[];qwen2_workers=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            cmd=p.read_bytes().replace(b'\0',b' ').decode(errors='replace')
            if str(root) in cmd and 'controller.py' in cmd:workers.append(int(p.parent.name))
            if str(root) in cmd and 'run_chartqa.py' in cmd and 'pipeline' in cmd:qwen2_workers.append(int(p.parent.name))
        except (FileNotFoundError,PermissionError):pass
    reserved=TEMP_BYTES*max(1,len(set(workers)))+QWEN2_ACTIVE_WRITE_ALLOWANCE*len(set(qwen2_workers))
    free=shutil.disk_usage(root).free;needed=len(outstanding)*WRITE_BYTES+reserved
    require(free>=needed,'Actual outstanding writes plus active temporary reservations do not fit')
    return dict(free_bytes=free,outstanding=outstanding,weight_and_masks_bytes=len(outstanding)*WRITE_BYTES,
                active_worker_pids=sorted(set(workers)),temporary_reserved_bytes=reserved,
                other_Qwen2_worker_pids=sorted(set(qwen2_workers)),
                fixed_reserve_bytes=0,projected_remaining_bytes=free-needed)


def gate(args):
    ready=verify(args.readiness)
    require(ready['root']==str(args.root) and ready['run']==str(args.run),'Readiness root differs')
    if args.kind!='smoke':
        activation=args.run/'activation.json'
        a=json.loads(activation.read_text())
        require(a['status']=='active' and a['readiness_sha256']==sha(args.readiness),'Formal gate not active')
        require(set(a['smoke_certificates'])==set(VARIANTS),'Missing four smoke certificates')
        require(len(a['evidence_files'])==4,'Missing smoke evidence files')
        for path,h in a['evidence_files'].items():require(sha(path)==h,'Activation evidence changed')
        for variant,cert in a['smoke_certificates'].items():
            require(a['evidence_files'].get(cert['path'])==cert['sha256'],'Smoke certificate not locked')
            x=json.loads(Path(cert['path']).read_text())
            require(x['status']=='verified_real_GPU_smoke' and x['variant']==variant,'Invalid smoke certificate')
            require(x['compatibility']==a['compatibility'],'Activation compatibility changed')
            require(x['acceptance']['passed'] and x['acceptance']['tensors']==750 and x['acceptance']['targets']==252,
                    'Smoke acceptance incomplete')
    return ready


def main(args):
    ready=gate(args)
    name=job_id(args.kind,args.source,args.variant)
    assignment_path=args.run/'assignments'/(name+'.json')
    assignment=json.loads(assignment_path.read_text())
    require(assignment==dict(job_id=name,kind=args.kind,source=args.source,variant=args.variant,host=args.host),
            'Missing/mismatched immutable assignment')
    # Same GPU lock used by the existing Qwen2 pipeline, without changing its
    # files or reserve policy. OS releases locks; lock files are never unlinked.
    gpu_locks=args.root/'.chartqa_n128_locks';gpu_locks.mkdir(exist_ok=True)
    task_locks=args.run/'locks';task_locks.mkdir(exist_ok=True)
    handles=[]
    for path in (gpu_locks/(args.uuid+'.lock'),task_locks/(name+'.lock')):
        handle=path.open('a+');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(handle)
    job=args.run/'jobs'/name;job.mkdir(parents=True,exist_ok=True)
    worker=args.run/'workers'/(str(time.time_ns())+'_'+name);worker.mkdir(parents=True)
    write_new(worker/'worker.json',dict(pid=os.getpid(),host=args.host,hostname=socket.gethostname(),uuid=args.uuid,
        job_id=name,kind=args.kind,started=time.time(),readiness_sha256=sha(args.readiness)))
    phases=([] if args.kind=='dense' else ['prune','accept'])
    phases += sum((['eval_'+s,'score_'+s] for s in SOURCES),[])
    try:
        for phase in phases:
            out=job/'phases'/phase
            if completed(out):continue
            require(not out.exists(),'Unfinished phase retained; diagnose before selective retry: '+str(out))
            gate(args)
            # Serialize admission with other Qwen3 launches. Per-worker temporary
            # reservations stay counted for the life of its actual process.
            with (task_locks/'storage_admission.lock').open('a+') as admission:
                fcntl.flock(admission,fcntl.LOCK_EX)
                storage=budget(args.root,args.run,args.host,assignment)
            first=snapshot();idle(first,args.uuid);time.sleep(3.5);second=snapshot();idle(second,args.uuid)
            out.mkdir(parents=True,exist_ok=False)
            env=os.environ.copy();is_cpu=phase=='accept' or phase.startswith('score_')
            env.update(CUDA_VISIBLE_DEVICES='' if is_cpu else args.uuid,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                OPENBLAS_NUM_THREADS='2',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',
                HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            code=Path(ready['code'])
            if phase.startswith('score_'):
                source=phase.removeprefix('score_')
                command=[str(args.root/'envs/qwen2vl/bin/python'),'-u',str(code/'eval_bridge.py'),'score','--root',str(args.root),
                    '--prepared',ready['prepared'],'--source',source,'--responses',str(job/'phases'/('eval_'+source)/'generation/responses.jsonl'),
                    '--output',str(out/'scored')]
            else:
                command=[str(args.root/'envs/qwen3vl/bin/python'),'-u',str(code/'runner.py'),'--root',str(args.root),
                    '--run',str(args.run),'--job',str(job),'--output',str(out),'--readiness',str(args.readiness),
                    '--phase',phase,'--variant',args.variant,'--source',args.source]
            if args.kind=='smoke':command.append('--smoke')
            write_new(out/'launch.json',dict(command=command,storage=storage,snapshot1=first,snapshot2=second,
                                           started=time.time(),assignment_sha256=sha(assignment_path)))
            idle(snapshot(),args.uuid)
            with (out/'run.log').open('x') as log:
                p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                write_new(out/'child.json',dict(pid=p.pid,ppid=os.getpid(),started=time.time(),command=command))
                rc=p.wait()
            write_new(out/'exit.json',dict(exit_code=rc,finished=time.time()))
            require(rc==0,'Phase failed; complete traceback retained in '+str(out/'run.log'))
            success=out/'scored/result.json' if phase.startswith('score_') else out/'success.json'
            require(success.exists(),'Missing successful result')
            write_new(out/'.done',dict(phase=phase,artifacts={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*'))
                if p.is_file() and p.name not in ('.done','run.log')}))
        write_new(job/'success.json',dict(passed=True,kind=args.kind,source=args.source,variant=args.variant,
            checkpoint=None if args.kind=='dense' else str(job/'checkpoint'),
            phases={p:sha(job/'phases'/p/'.done') for p in phases},finished=time.time()))
        write_new(worker/'exit.json',dict(exit_code=0,finished=time.time()))
    except BaseException:
        write_new(worker/'error.json',dict(traceback=traceback.format_exc(),time=time.time()))
        raise
    finally:
        for h in handles:h.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','run','readiness'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--kind',choices=['smoke','formal','dense'],required=True);p.add_argument('--source',choices=SOURCES,required=True)
    p.add_argument('--variant',choices=[*VARIANTS,'dense'],required=True);p.add_argument('--host',choices=['112','115'],required=True)
    p.add_argument('--uuid',required=True);main(p.parse_args())
