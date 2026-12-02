"""Explicit immutable CPU readiness; this is NOT formal activation."""
import argparse
import json
from pathlib import Path
import sys

from artifacts import require,sha,write_new,digest


def create(root,run,code,tests,prepared,output):
    import torch,transformers
    from safetensors import safe_open
    from adapter import TARGET_RE
    from science import SOURCE_SHA256,load_science
    root,run,code,prepared=map(Path,(root,run,code,prepared))
    result=json.loads(Path(tests).read_text())
    require(result['passed'] and result['run']>=29 and not result['failures'] and not result['errors'] and not result['skipped'], 'CPU tests not passed')
    require(result['source_sha256']=={p.name:sha(p) for p in code.glob('*.py')},'Tests belong to another source revision')
    require(transformers.__version__=='4.57.1' and torch.__version__=='2.6.0+cu124','Unvalidated environment')
    calib=run/'calibration_preparation_v1/calibration.json'
    c=json.loads(calib.read_text());require(c['status']=='passed' and c['original_rows']==512,'Missing calibration proof')
    e=json.loads((prepared/'manifest.json').read_text())
    require(e['calibration_proof_sha256']==sha(calib),'Evaluation/calibration differ')
    for name,h in e['files'].items():require(sha(prepared/name)==h,'Evaluation preparation changed')
    extra_proofs=[]
    for directory,mode in [('cpu_scoring_fixtures_v1','score'),('cpu_eval_processor_v1','processor')]:
        p=run/directory/'proof.json';fixture=json.loads(p.read_text())
        require(fixture['passed'] and fixture['mode']==mode and fixture['manifest_sha256']==sha(prepared/'manifest.json'),
                'Actual evaluation interface test missing/different')
        for name in ('data.py','eval_bridge.py','generation.py','overlap.py','artifacts.py'):
            require(fixture['code'][name]==sha(code/name),'Actual evaluation fixture used different implementation')
        extra_proofs.append(p)
    original=root/'project/ATV-Pruning/qwen/activation_aware_pruner.py'
    require(sha(original)==SOURCE_SHA256,'Numerical kernel changed')
    model=root/'model/Qwen3-VL-8B-Instruct'
    tensors={}
    for p in sorted(model.glob('*.safetensors')):
        with safe_open(p,framework='pt',device='cpu') as f:
            for n in f.keys():
                require(n not in tensors,'Duplicate dense tensor')
                s=f.get_slice(n);tensors[n]=dict(shape=s.get_shape(),dtype=s.get_dtype())
    target={n:int(torch.tensor(v['shape']).prod()) for n,v in tensors.items() if TARGET_RE.fullmatch(n)}
    require(len(tensors)==750 and len(target)==252 and sum(target.values())==6945767424,'Dense scope differs')
    require({v['dtype'] for v in tensors.values()}=={'BF16'},'Dense not BF16')
    science=load_science(original);allocations=[]
    for scores in ({n:1.0 for n in target},{n:(i+1)/252 for i,n in enumerate(target)}):
        ratios,details=science.allocate_tamp_layer_sparsity(.5,scores,target,.6)
        counts={n:tensors[n]['shape'][0]*int(tensors[n]['shape'][1]*ratios[n]) for n in target}
        require(all(0<=r<=.6 for r in ratios.values()),'Infeasible TAMP cap')
        allocations.append(dict(ratios=ratios,details=details,per_row_floor_total=sum(counts.values())))
    files={str(p):sha(p) for p in sorted(code.glob('*.py'))}
    files[str(code/'request.json')]=sha(code/'request.json')
    for p in (calib,Path(tests),prepared/'manifest.json',original,*extra_proofs):files[str(p)]=sha(p)
    import inspect
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLConfig, Qwen3VLProcessor
    from data import processor_for
    processor=processor_for(model)
    for cls in (Qwen3VLForConditionalGeneration,Qwen3VLConfig,Qwen3VLProcessor,type(processor.image_processor)):
        p=Path(inspect.getfile(cls));files[str(p)]=sha(p)
    for p in sorted(model.iterdir()):
        if p.is_file():files[str(p)]=sha(p)
    proof=dict(status='cpu_ready_not_GPU_validated_not_activated',root=str(root),run=str(run),code=str(code),
        prepared=str(prepared),files=files,source_inventory=sorted(p.name for p in code.glob('*.py')),
        dense_tensors=tensors,original_kernel_sha256=SOURCE_SHA256,tests=result,
        real_dimensions_TAMP_cap06_feasible=allocations,versions=dict(torch=torch.__version__,transformers=transformers.__version__),
        formal_launch_authorized=json.loads((code/'request.json').read_text())['formal_launch_authorized'],
        evaluation_counts=e['counts'])
    write_new(output,proof)


def verify(path):
    proof=json.loads(Path(path).read_text())
    require(proof['status']=='cpu_ready_not_GPU_validated_not_activated','Invalid readiness status')
    code=Path(proof['code'])
    require(sorted(p.name for p in code.glob('*.py'))==proof['source_inventory'],'Code inventory changed')
    require(Path(__file__).resolve().parent==code.resolve(),'Running wrong code revision')
    for p,h in proof['files'].items():require(sha(p)==h,'Frozen input changed: '+p)
    return proof


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--run',required=True)
    ap.add_argument('--code',required=True);ap.add_argument('--tests',required=True);ap.add_argument('--prepared',required=True)
    ap.add_argument('--output',required=True);a=ap.parse_args();create(**vars(a))
