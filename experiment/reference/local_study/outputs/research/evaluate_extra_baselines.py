"""Paired follow-up: native persistent normalization state, same frozen main streams."""
import argparse,datetime,hashlib,itertools,json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from core import HERE,ROOT,setup,environment,clean_data,corrupt_data,tensor_images,sha256
from evaluate import indices_for,ordering,metrics
from extra_baselines import METHODS,OFFICIAL_FILES
from packed_extra_baselines import PackedStreamBaselines

LOCAL_FILES=['core.py','evaluate.py','vendor/resnet.py','extra_baselines.py',
             'packed_extra_baselines.py','evaluate_extra_baselines.py']

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

@torch.inference_mode()
def group(predictor,dataset,data,labels,streams,B):
    G=len(streams);N=len(streams[0]['indices']);M=len(METHODS)
    arrays={k:np.empty((M,G,N),dtype=dtype) for k,dtype in
            [('predictions',np.int16),('confidence',np.float32),('nll',np.float32),('brier',np.float32)]}
    predictor.reset()
    for start in range(0,N,B):
        size=min(B,N-start)
        ids=np.stack([s['indices'][start:start+size] for s in streams])
        images=np.concatenate([data[s['severity']][ids[g]] for g,s in enumerate(streams)])
        inputs=tensor_images(images,dataset)
        logits=torch.stack(predictor.predict(inputs)).reshape(M,G,size,-1)
        assert torch.isfinite(logits).all(),'Nonfinite model output'
        # Labels enter only the scoring code, after prediction and state updates.
        target=torch.as_tensor(labels[ids],device='cuda',dtype=torch.long)
        logp=logits.log_softmax(-1);p=logp.exp()
        confidence,pred=p.max(-1)
        target_index=target[None,:,:,None].expand(M,G,size,1)
        nll=-logp.gather(-1,target_index).squeeze(-1)
        brier=p.square().sum(-1)-2*p.gather(-1,target_index).squeeze(-1)+1
        for key,value in [('predictions',pred),('confidence',confidence),('nll',nll),('brier',brier)]:
            arrays[key][:,:,start:start+size]=value.cpu().numpy()
    return arrays

def run(config):
    setup()
    out=HERE/'results'/config['name'];out.mkdir(parents=True,exist_ok=True)
    canonical=json.dumps(config,sort_keys=True,indent=2)
    digest=hashlib.sha256(canonical.encode()).hexdigest()
    path=out/'config.json'
    if path.exists():assert path.read_text()==canonical
    else:path.write_text(canonical)
    original=json.loads((HERE/'main_config.json').read_text())
    assert sha256(HERE/'main_config.json')==config['original_config_sha256']
    paths=[HERE/f for f in LOCAL_FILES]+OFFICIAL_FILES
    hashes={str(p.relative_to(ROOT)).replace('\\','/'):sha256(p) for p in paths}
    assert hashes==config['implementation_sha256'],'Follow-up code changed after freeze'
    manifest=out/'run_manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['implementation_sha256']==hashes
    else:
        for p in paths:
            dest=out/'source'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
        manifest.write_text(json.dumps({'created_utc':now(),'config_sha256':digest,
            'implementation_sha256':hashes,'environment':environment(),'official_repositories':config['official_repositories']},indent=2))
    assert METHODS==config['methods']
    B=64
    for model in original['models']:
        dataset,arch=model['dataset'],model['architecture']
        _,labels=clean_data(dataset)
        subset=indices_for(labels,original['split'],original['per_class'])
        predictors={}
        for corruption in original['corruptions']:
            severities=[0] if corruption=='clean' else original['severities']
            streams=[]
            for sev,regime,seed in itertools.product(severities,original['regimes'],original['seeds']):
                key=f'{dataset}_{arch}_{corruption}_s{sev}_b{B}_{regime}_seed{seed}'
                streams.append({'key':key,'severity':sev,'regime':regime,'seed':seed,
                                'indices':ordering(subset,labels,regime,seed)})
            if all((out/(s['key']+'.json')).exists() and (out/(s['key']+'.npz')).exists() for s in streams):continue
            G=len(streams)
            if G not in predictors:
                predictors[G]=PackedStreamBaselines(dataset,arch,[s['seed'] for s in streams],B)
            data={}
            for sev in severities:
                x,y=corrupt_data(dataset,corruption,sev)
                assert np.array_equal(y,labels)
                data[sev]=x
            start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
            result=group(predictors[G],dataset,data,labels,streams,B)
            elapsed=time.perf_counter()-start
            for g,s in enumerate(streams):
                meta=out/(s['key']+'.json');raw=out/(s['key']+'.npz')
                if meta.exists() and raw.exists():continue
                z={k:v[:,g] for k,v in result.items()}
                z.update(indices=s['indices'],labels=labels[s['indices']],method_names=np.array(METHODS))
                rows=[{'method':m,**metrics(z['predictions'][i],z['confidence'][i],z['nll'][i],z['brier'][i],z['labels'])}
                      for i,m in enumerate(METHODS)]
                np.savez_compressed(raw,**z)
                record={'dataset':dataset,'architecture':arch,'corruption':corruption,'severity':s['severity'],
                        'batch_size':B,'regime':s['regime'],'seed':s['seed'],'config_sha256':digest,
                        'group_wall_seconds':elapsed,'group_streams':G,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),
                        'raw_sha256':sha256(raw),'metrics':rows}
                meta.write_text(json.dumps(record,indent=2))
            progress={'last_completed_group':f'{dataset}_{arch}_{corruption}','time_utc':now(),
                      'saved_conditions':len(list(out.glob('*.npz'))),'group_seconds':elapsed}
            (out/'progress.json').write_text(json.dumps(progress,indent=2))
            print('DONE',json.dumps(progress),flush=True)
        del predictors;torch.cuda.empty_cache()
        print('MODEL COMPLETE',dataset,arch,flush=True)
        subprocess.run([sys.executable,'-u',str(HERE/'analyze_extra_baselines.py'),
                        '--dataset',dataset,'--architecture',arch],check=True,cwd=ROOT)
    assert len(list(out.glob('*.npz')))==1368
    (out/'COMPLETE.json').write_text(json.dumps({'config_sha256':digest,'finished_utc':now()},indent=2))
    print('FOLLOW-UP EVALUATION COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=HERE/'extra_baselines_config.json')
    a=p.parse_args();run(json.loads(a.config.read_text()))
