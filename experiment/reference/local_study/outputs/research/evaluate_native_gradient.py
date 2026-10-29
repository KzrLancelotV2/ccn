"""Native gradient follow-up with a resumable preflight stopping boundary."""
import argparse,datetime,hashlib,importlib,itertools,json,shutil,time
import numpy as np
import torch
from core import HERE,ROOT,setup,environment,clean_data,corrupt_data,tensor_images,sha256
from evaluate import indices_for,ordering,metrics

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def group(predictor,dataset,data,labels,streams,methods,B,input_raw):
    G=len(streams);N=len(streams[0]['indices']);M=len(methods)
    arrays={k:np.empty((M,G,N),dtype=dtype) for k,dtype in
            [('predictions',np.int16),('confidence',np.float32),('nll',np.float32),('brier',np.float32)]}
    predictor.reset()
    for start in range(0,N,B):
        size=min(B,N-start)
        ids=np.stack([s['indices'][start:start+size] for s in streams])
        images=np.concatenate([data[s['severity']][ids[g]] for g,s in enumerate(streams)])
        inputs=(torch.as_tensor(np.ascontiguousarray(images.transpose(0,3,1,2)),device='cuda').float()/255
                if input_raw else tensor_images(images,dataset))
        values=predictor.predict(inputs)
        # Graphs and labels never enter subsequent adaptation steps.
        with torch.no_grad():
            logits=torch.stack([v.detach() for v in values]).reshape(M,G,size,-1)
            assert torch.isfinite(logits).all(),'Nonfinite model output'
            target=torch.as_tensor(labels[ids],device='cuda',dtype=torch.long)
            logp=logits.log_softmax(-1);p=logp.exp();confidence,pred=p.max(-1)
            target_index=target[None,:,:,None].expand(M,G,size,1)
            nll=-logp.gather(-1,target_index).squeeze(-1)
            brier=p.square().sum(-1)-2*p.gather(-1,target_index).squeeze(-1)+1
            for key,value in [('predictions',pred),('confidence',confidence),('nll',nll),('brier',brier)]:
                arrays[key][:,:,start:start+size]=value.cpu().numpy()
    return arrays

def run(config,stop_after=None):
    setup();out=HERE/'results'/config['name'];out.mkdir(parents=True,exist_ok=True)
    canonical=json.dumps(config,sort_keys=True,indent=2);digest=hashlib.sha256(canonical.encode()).hexdigest()
    path=out/'config.json'
    if path.exists():assert path.read_text()==canonical
    else:path.write_text(canonical)
    original=json.loads((HERE/'main_config.json').read_text())
    assert sha256(HERE/'main_config.json')==config['original_config_sha256']
    for rel,h in config['implementation_sha256'].items():assert sha256(ROOT/rel)==h,rel
    for rel,h in config['validation_sha256'].items():assert sha256(ROOT/rel)==h,rel
    for rel,h in config.get('calibration_sha256',{}).items():assert sha256(ROOT/rel)==h,rel
    manifest=out/'run_manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['config_sha256']==digest
    else:
        for rel in config['implementation_sha256']:
            dest=out/'source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
        manifest.write_text(json.dumps({'created_utc':now(),'config_sha256':digest,
            'implementation_sha256':config['implementation_sha256'],'environment':environment()},indent=2))
    module=importlib.import_module(config['module']);assert module.METHODS==config['methods']
    factory=getattr(module,config['factory']);B=64
    saved=sum(p.with_suffix('.json').exists() for p in out.glob('*.npz'))
    if stop_after is not None and saved>=stop_after:
        print('PREFLIGHT CONDITIONS ALREADY SAVED',flush=True);return
    for model in original['models']:
        dataset,arch=model['dataset'],model['architecture'];_,labels=clean_data(dataset)
        subset=indices_for(labels,original['split'],original['per_class']);predictors={}
        for corruption in original['corruptions']:
            severities=[0] if corruption=='clean' else original['severities'];streams=[]
            for sev,regime,seed in itertools.product(severities,original['regimes'],original['seeds']):
                key=f'{dataset}_{arch}_{corruption}_s{sev}_b{B}_{regime}_seed{seed}'
                streams.append({'key':key,'severity':sev,'regime':regime,'seed':seed,
                                'indices':ordering(subset,labels,regime,seed)})
            data={}
            for offset in range(0,len(streams),config['stream_group_size']):
                chunk=streams[offset:offset+config['stream_group_size']]
                if all((out/(s['key']+'.json')).exists() and (out/(s['key']+'.npz')).exists() for s in chunk):continue
                G=len(chunk);seeds=tuple(s['seed'] for s in chunk)
                if seeds not in predictors:predictors[seeds]=factory(dataset,arch,list(seeds),B)
                for s in chunk:
                    if s['severity'] not in data:
                        x,y=corrupt_data(dataset,corruption,s['severity']);assert np.array_equal(y,labels)
                        data[s['severity']]=x
                start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
                result=group(predictors[seeds],dataset,data,labels,chunk,module.METHODS,B,config['input_raw'])
                elapsed=time.perf_counter()-start
                for g,s in enumerate(chunk):
                    meta=out/(s['key']+'.json');raw=out/(s['key']+'.npz')
                    if meta.exists() and raw.exists():continue
                    z={k:v[:,g] for k,v in result.items()}
                    z.update(indices=s['indices'],labels=labels[s['indices']],method_names=np.array(module.METHODS))
                    rows=[{'method':m,**metrics(z['predictions'][i],z['confidence'][i],z['nll'][i],z['brier'][i],z['labels'])}
                          for i,m in enumerate(module.METHODS)]
                    temporary=raw.with_suffix('.pending.npz');np.savez_compressed(temporary,**z);temporary.replace(raw)
                    record={'dataset':dataset,'architecture':arch,'corruption':corruption,'severity':s['severity'],
                            'batch_size':B,'regime':s['regime'],'seed':s['seed'],'config_sha256':digest,
                            'group_wall_seconds':elapsed,'group_streams':G,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),
                            'raw_sha256':sha256(raw),'metrics':rows}
                    meta.write_text(json.dumps(record,indent=2))
                progress={'last_completed':chunk[-1]['key'],'time_utc':now(),
                          'saved_conditions':len(list(out.glob('*.npz'))),'group_seconds':elapsed}
                (out/'progress.json').write_text(json.dumps(progress,indent=2));print('DONE',json.dumps(progress),flush=True)
                if stop_after is not None and progress['saved_conditions']>=stop_after:
                    print('PREFLIGHT READY; full-stream replay required before continuation',flush=True);return
        del predictors;torch.cuda.empty_cache();print('MODEL COMPLETE',dataset,arch,flush=True)
    assert len(list(out.glob('*.npz')))==1368
    (out/'COMPLETE.json').write_text(json.dumps({'config_sha256':digest,'finished_utc':now()},indent=2))
    print('FOLLOW-UP EVALUATION COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('config');p.add_argument('--stop-after',type=int);a=p.parse_args()
    run(json.loads((HERE/a.config).read_text()),a.stop_after)
