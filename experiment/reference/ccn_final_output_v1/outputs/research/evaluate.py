"""Reproducible, resumable evaluation. No test labels enter deployable methods."""
import argparse, datetime, hashlib, json, time, shutil
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from core import (HERE,STANDARD,DEVELOPMENT,setup,environment,obtain_predictor,
                  clean_data,corrupt_data,partitions,tensor_images,sha256)

def pilot_methods():
    methods=[{'name':'source','kind':'source'}, {'name':'batch_bn','kind':'batch'},
             {'name':'early_bn','kind':'batch','depth_limit':1/3},
             {'name':'hybrid_ttn','kind':'hybrid'}]
    for a in [.1,.25,.5,.75]:
        methods.append({'name':f'mix_{a}','kind':'mix','alpha':a})
    for a in [.25,.5,1.]:
        for prior,first in [('source_soft','source'),('source_hard','source'),('hybrid_hard','hybrid')]:
            methods.append({'name':f'ccn_{prior}_{a}','kind':'ccn','alpha':a,'prior':prior,'first_pass':first})
    methods.extend([
      {'name':'ccn_uniform_0.5','kind':'ccn','alpha':.5,'prior':'uniform'},
      {'name':'ccn_oracle_0.5','kind':'ccn','alpha':.5,'prior':'oracle'},
      {'name':'ccn_oracle_1.0','kind':'ccn','alpha':1.,'prior':'oracle'},
      {'name':'ccn_mean_hybrid_0.5','kind':'ccn','alpha':.5,'prior':'hybrid_hard','first_pass':'hybrid','mean_only':True},
    ])
    return methods

def indices_for(y,split,per_class):
    dev,test=partitions(y)
    ids=dev if split=='development' else test
    if per_class:
        rng=np.random.default_rng(76291)
        ids=np.sort(np.concatenate([rng.permutation(ids[y[ids]==c])[:per_class] for c in range(int(y.max()+1))]))
    return ids

def ordering(ids,y,regime,seed):
    rng=np.random.default_rng(seed)
    if regime=='iid':return rng.permutation(ids)
    if regime=='class_sorted':
        return np.concatenate([rng.permutation(ids[y[ids]==c]) for c in rng.permutation(int(y.max()+1))])
    raise ValueError(regime)

def metrics(pred,confidence,nll,brier,y):
    correct=pred==y
    bins=np.minimum((confidence*15).astype(int),14)
    ece=sum(abs(correct[bins==b].mean()-confidence[bins==b].mean())*(bins==b).mean()
            for b in range(15) if np.any(bins==b))
    return {'accuracy':float(correct.mean()),'nll':float(nll.mean()),'brier':float(brier.mean()),
            'ece15':float(ece),'count':len(y)}

@torch.inference_mode()
def condition(predictor,dataset,x,y,ids,B,methods,pack=256):
    M,N=len(methods),len(ids)
    predictions=np.empty((M,N),dtype=np.int16)
    confidences=np.empty((M,N),dtype=np.float32)
    nlls=np.empty((M,N),dtype=np.float32)
    briers=np.empty((M,N),dtype=np.float32)
    elapsed=np.zeros(M)
    pack=max(B,(pack//B)*B)
    cursor=0
    while cursor<N:
        remaining=N-cursor
        size=min(pack,(remaining//B)*B) if remaining>=B else remaining
        batch_size=B if size>=B else size
        ix=ids[cursor:cursor+size]
        inputs=tensor_images(x[ix],dataset)
        target=torch.as_tensor(y[ix],device='cuda',dtype=torch.long)
        for k,method in enumerate(methods):
            oracle=None
            if method.get('prior')=='oracle':
                oracle=F.one_hot(target,predictor.nclass).float().reshape(-1,batch_size,predictor.nclass).mean(1)
            torch.cuda.synchronize(); start=time.perf_counter()
            logits=predictor.predict(inputs,batch_size,method,oracle_prior=oracle)
            torch.cuda.synchronize(); elapsed[k]+=time.perf_counter()-start
            logp=logits.log_softmax(-1); probs=logp.exp()
            conf,pred=probs.max(-1)
            nll=-logp[torch.arange(size,device='cuda'),target]
            brier=probs.square().sum(-1)-2*probs[torch.arange(size,device='cuda'),target]+1
            assert torch.isfinite(logits).all(),method
            predictions[k,cursor:cursor+size]=pred.cpu().numpy()
            confidences[k,cursor:cursor+size]=conf.cpu().numpy()
            nlls[k,cursor:cursor+size]=nll.cpu().numpy()
            briers[k,cursor:cursor+size]=brier.cpu().numpy()
        cursor+=size
    rows=[]
    for k,method in enumerate(methods):
        rows.append({'method':method['name'],**metrics(predictions[k],confidences[k],nlls[k],briers[k],y[ids]),
                     'inference_seconds':float(elapsed[k])})
    arrays={'indices':ids,'labels':y[ids],'predictions':predictions,'confidence':confidences,
            'nll':nlls,'brier':briers,'method_names':np.array([m['name'] for m in methods])}
    return rows,arrays

def run(config):
    setup()
    name=config['name']; out=HERE/'results'/name
    out.mkdir(parents=True,exist_ok=True)
    config_json=json.dumps(config,sort_keys=True,indent=2)
    config_hash=hashlib.sha256(config_json.encode()).hexdigest()
    config_path=out/'config.json'
    if config_path.exists():
        assert config_path.read_text()==config_json,'Configuration changed: use a new run name'
    else:config_path.write_text(config_json)
    manifest=out/'run_manifest.json'
    code_files=[HERE/'core.py',HERE/'evaluate.py',HERE/'vendor'/'resnet.py']
    hashes={str(f.relative_to(HERE)):sha256(f) for f in code_files}
    if not manifest.exists():
        for f in code_files:
            dest=out/'source'/f.relative_to(HERE)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(f,dest)
        manifest.write_text(json.dumps({'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'config_sha256':config_hash,'environment':environment(),
          'source_sha256':hashes},indent=2))
    else:
        assert json.loads(manifest.read_text())['source_sha256']==hashes,'Implementation changed: use a new run name'
    for model_cfg in config['models']:
        dataset,arch=model_cfg['dataset'],model_cfg['architecture']
        predictor=obtain_predictor(dataset,arch,per_class=config.get('calibration_per_class',200))
        _,clean_y=clean_data(dataset)
        subset=indices_for(clean_y,config['split'],config.get('per_class',0))
        # Warm up on source training data: never inspect held-out target labels here.
        warm_x,_=clean_data(dataset,train=True)
        warm=tensor_images(warm_x[:128],dataset)
        for m in config['methods']:
            if m.get('prior')!='oracle': predictor.predict(warm,32,m)
        torch.cuda.reset_peak_memory_stats()
        corruptions=config['corruptions']
        for corruption in corruptions:
            severities=[0] if corruption=='clean' else config['severities']
            for severity in severities:
                x,y=corrupt_data(dataset,corruption,severity)
                assert np.array_equal(y,clean_y),'CIFAR-C labels do not align with clean test identities'
                for B in config['batch_sizes']:
                    for regime in config['regimes']:
                        for seed in config['seeds']:
                            key=f'{dataset}_{arch}_{corruption}_s{severity}_b{B}_{regime}_seed{seed}'
                            meta=out/f'{key}.json'; raw=out/f'{key}.npz'
                            if meta.exists() and raw.exists():
                                assert json.loads(meta.read_text())['config_sha256']==config_hash
                                continue
                            ids=ordering(subset,y,regime,seed)
                            start=time.perf_counter()
                            rows,arrays=condition(predictor,dataset,x,y,ids,B,config['methods'],config.get('pack_size',256))
                            np.savez_compressed(raw,**arrays)
                            record={'dataset':dataset,'architecture':arch,'corruption':corruption,'severity':severity,
                                    'batch_size':B,'regime':regime,'seed':seed,'config_sha256':config_hash,
                                    'wall_seconds':time.perf_counter()-start,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),
                                    'raw_sha256':sha256(raw),'metrics':rows}
                            meta.write_text(json.dumps(record,indent=2))
                            summary=' '.join(f'{r["method"]}={100*r["accuracy"]:.1f}' for r in rows)
                            print(f'DONE {key} {record["wall_seconds"]:.1f}s {summary}',flush=True)
                            (out/'progress.json').write_text(json.dumps({'last_completed':key,'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2))
        del predictor
        torch.cuda.empty_cache()
    (out/'COMPLETE.json').write_text(json.dumps({'config_sha256':config_hash,'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2))
    print('RUN COMPLETE',name,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path)
    p.add_argument('--write-pilot',action='store_true')
    a=p.parse_args()
    if a.write_pilot:
        c={'name':'pilot_v1','split':'development','per_class':100,
           'models':[{'dataset':'cifar10','architecture':'resnet20'}],
           'corruptions':['clean']+DEVELOPMENT,'severities':[3,5],
           'batch_sizes':[16,64,128],'regimes':['iid','class_sorted'],'seeds':[0],
           'pack_size':256,'calibration_per_class':200,'methods':pilot_methods()}
        (HERE/'pilot_config.json').write_text(json.dumps(c,indent=2))
    elif a.config:run(json.loads(a.config.read_text()))
    else:p.error('Specify --config or --write-pilot')
