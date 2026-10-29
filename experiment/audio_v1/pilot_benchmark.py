"""Execution mask of full benchmark; outputs remain directly reusable."""
import argparse, gc
from audio_v1.common import *
from audio_v1.corruptions import cache_features
from audio_v1.prepare import ordered_ids
from audio_v1.ports import build
from src.normalization import output_em

def metrics(y,p,k):
    cm=np.bincount(np.asarray(y)*k+np.asarray(p),minlength=k*k).reshape(k,k)
    den=cm.sum(1)+cm.sum(0);f1=np.divide(2*cm.diagonal(),den,out=np.zeros(k),where=den>0)
    return {'accuracy':float(np.trace(cm)/cm.sum()),'macro_f1':float(f1.mean()),'n':int(cm.sum()),'confusion_matrix':cm.tolist()}

def result_key(kind,level,regime,seed,method):return f'{kind}_L{level}__{regime}__{seed}__{method}'

def run(ds,fold):
    torch.set_num_threads(8);name=job_name(ds,fold);dest=CKPT/name;out=OUT/name;out.mkdir(parents=True,exist_ok=True)
    scope=json.loads((HERE/'pilot_scope.json').read_text())
    assert [ds,fold] in scope['jobs']
    verified=json.loads((MAN/(name+'_pilot_validated.json')).read_text());assert verified['status']=='passed'
    assert verified['pilot_scope_sha256']==digest(HERE/'pilot_scope.json')
    for f,h in verified['code_sha256'].items():assert digest(HERE/f)==h,('Code changed after port validation',f)
    checkpoint_sha=digest(dest/'best.pt');assert checkpoint_sha==verified['source_sha256']
    cal=torch.load(dest/'calibration.pt',map_location='cpu',weights_only=False);prior=cal['source_prior'].cuda()
    conditions=scope['conditions']
    expected=len(conditions)*len(scope['regimes'])*len(scope['stream_seeds'])*len(CFG['methods']);completed=0
    for kind,level in conditions:
        path,y,feature_info=cache_features(ds,fold,kind,level);data=np.load(path,mmap_mode='r')
        for method in CFG['methods']:
            for regime in scope['regimes']:
                for seed in scope['stream_seeds']:
                    key=result_key(kind,level,regime,seed,method);folder=out/key;folder.mkdir(exist_ok=True);summary=folder/'summary.json'
                    if summary.exists():
                        saved=json.loads(summary.read_text());assert saved['complete'] and saved['source_sha256']==checkpoint_sha
                        assert digest(folder/'predictions.npz')==saved['raw_sha256'];completed+=1;continue
                    seed_all(seed);adapter=build(method,ds,fold,cal);ids=ordered_ids(y,regime,seed)
                    assert len(np.unique(ids))==len(y) and set(ids)==set(range(len(y)))
                    logits=[];extension=[];hybrid=[];source=[];qvals=[];seconds=[]
                    torch.cuda.reset_peak_memory_stats()
                    for start in range(0,len(ids),CFG['batch_size']):
                        ii=ids[start:start+CFG['batch_size']];x=torch.from_numpy(np.array(data[ii],copy=True)).cuda()
                        torch.cuda.synchronize();tic=time.perf_counter()
                        with torch.no_grad():z=adapter(x)
                        torch.cuda.synchronize();seconds.append(time.perf_counter()-tic)
                        if not torch.isfinite(z).all():raise RuntimeError((name,key,start,'nonfinite logits'))
                        with torch.no_grad():
                            logits.append(z.cpu().numpy());extension.append(output_em(z,prior).cpu().numpy())
                            if method=='ccn':
                                # Same INTERNAL prior, shared source checkpoint. Neither branch
                                # receives test labels or its own optimized output prior.
                                q=adapter.last['prior'];adapter.corrector.configure('hybrid',q);hybrid.append(adapter.corrector.model(x).cpu().numpy())
                                adapter.corrector.configure('source');source.append(adapter.corrector.model(x).cpu().numpy());qvals.append(q.cpu().numpy())
                        del x,z
                    peak=torch.cuda.max_memory_allocated();z=np.concatenate(logits);ez=np.concatenate(extension);labels=y[ids]
                    raw={'ids':ids,'labels':labels,'logits':z,'output_em_logits':ez,'batch_seconds':np.asarray(seconds)}
                    scores={'native':metrics(labels,z.argmax(1),classes(ds)),'output_em':metrics(labels,ez.argmax(1),classes(ds))}
                    if method=='ccn':
                        hz=np.concatenate(hybrid);sz=np.concatenate(source);raw.update(hybrid_shared_prior_logits=hz,source_logits=sz,internal_priors=np.stack(qvals))
                        scores['hybrid_shared_prior']=metrics(labels,hz.argmax(1),classes(ds));scores['source_shared_input']=metrics(labels,sz.argmax(1),classes(ds))
                    temp=folder/'predictions.tmp.npz';np.savez_compressed(temp,**raw);temp.replace(folder/'predictions.npz')
                    result={'complete':True,'dataset':ds,'fold':fold,'method':method,'corruption':kind,'level':level,'regime':regime,'stream_seed':seed,'source_seed':CFG['source_seed'],'source_sha256':checkpoint_sha,'feature_sha256':feature_info['sha256'],'protocol_sha256':digest(HERE/'protocol.json'),'validation_sha256':digest(MAN/(name+'_pilot_validated.json')),'raw_sha256':digest(folder/'predictions.npz'),'scores':scores,'timing':{'adapter_seconds':sum(seconds),'mean_batch_seconds_excluding_first':float(np.mean(seconds[1:])) if len(seconds)>1 else None,'peak_allocated_bytes':peak,'frontend_excluded':True,'extra_attribution_forwards_excluded_from_latency':True,'peak_memory_includes_attribution':method=='ccn','timing_scope':'sequential GPU0 run, cached logmel input; shared-server contention not independently controlled'}}
                    atomic_json(summary,result);completed+=1
                    atomic_json(MAN/(name+'_pilot_benchmark.json'),{'status':'running','completed':completed,'expected':expected,'last':key,'updated':time.time()})
                    print(name,completed,expected,key,scores['native']['accuracy'],flush=True)
                    del adapter;gc.collect();torch.cuda.empty_cache()
    atomic_json(out/'PILOT_COMPLETE.json',{'complete':True,'conditions':completed,'expected':expected,'source_sha256':checkpoint_sha})
    atomic_json(MAN/(name+'_pilot_benchmark.json'),{'status':'complete','completed':completed,'expected':expected})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--fold',type=int,default=0);a=ap.parse_args();run(a.dataset,a.fold)
