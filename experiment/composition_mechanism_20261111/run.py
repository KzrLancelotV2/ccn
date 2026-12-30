"""Controlled composition/confounding diagnostic. Run on the existing GPU server."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys, json, time, fcntl, hashlib, csv, subprocess, traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from scripts import run_ccn_adopted as adopted
import core
from note_paper_v1.data import target
from note_paper_v1.common import setup, sha, atomic, save_npz, now

P=json.loads((HERE/'protocol.json').read_text())
OUT=ROOT/'results'/P['name']

def csvout(p,rows):
    tmp=p.with_suffix('.pending.csv')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(p)

def state_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def schedule(y,base):
    K=int(y.max())+1
    anchors=np.sort(np.random.default_rng(P['anchor_selection_seed']).choice(K,10,replace=False))
    records=[];histories={}
    for seed in P['seeds']:
        rng=np.random.default_rng(seed)
        per=np.full(K,1280//K,dtype=int);per[rng.permutation(K)[:1280%K]]+=1
        pools={c:rng.permutation(base[y[base]==c]) for c in range(K)}
        prefix=np.concatenate([pools[c][:per[c]] for c in range(K)]);rng.shuffle(prefix)
        pools={c:pools[c][per[c]:] for c in range(K)}
        assert all(len(x)>=64 for x in pools.values())
        histories[seed]=prefix
        for anchor in anchors:
            other=rng.permutation([c for c in range(K) if c!=anchor])
            for level,count in zip(P['composition_levels'],P['anchor_counts']):
                counts=np.zeros(K,dtype=int)
                if count is None:
                    seq=np.r_[anchor,other]
                    counts[:]=64//K;counts[seq[:64%K]]+=1
                else:
                    counts[anchor]=count
                    counts[other]=(64-count)//(K-1)
                    counts[other[:(64-count)%(K-1)]]+=1
                ids=np.concatenate([pools[c][:counts[c]] for c in range(K)])
                rng.shuffle(ids)
                assert len(ids)==len(np.unique(ids))==64 and not set(ids)&set(prefix)
                assert int(counts[anchor])==int(counts.max())
                records.append(dict(seed=seed,anchor=int(anchor),level=level,dominant=float(counts.max()/64),
                    classes=int((counts>0).sum()),indices=ids,prior=counts/64))
    return records,histories

@torch.inference_mode()
def collect(net,x,ids,ds):
    blocks={n:[] for n in P['layers']}
    def hook(n):
        def fn(m,args):
            z=args[0].double()
            blocks[n].append(torch.stack([z.mean((2,3)),z.square().mean((2,3))],1).cpu().numpy())
        return fn
    hs=[net.get_submodule(n).register_forward_pre_hook(hook(n)) for n in P['layers']]
    try:
        for at in range(0,len(ids),128):net(core.tensor_images(x[ids[at:at+128]],ds))
    finally:
        for h in hs:h.remove()
    return {n:np.concatenate(v) for n,v in blocks.items()}

def moment(x):
    mu=x[...,0,:];v=np.maximum(x[...,1,:]-mu*mu,1e-8)
    return mu,v

def transfer(mt,vt,mr,vr,ms,vs):
    a=np.sqrt(np.maximum(vt,1e-8)/np.maximum(vr,1e-8));b=mt-a*mr
    return a,b,a*ms+b,a*a*vs

def distance(m1,v1,m2,v2,vs):
    return float(np.sqrt(np.sum((m1-m2)**2+(np.sqrt(v1)-np.sqrt(v2))**2)/max(np.sum(vs),1e-8)))

def synthetic_gate():
    rng=np.random.default_rng(20261111)
    means=rng.normal(size=(10,16));var=rng.uniform(.1,2,size=(10,16));sec=var+means**2
    ms=rng.normal(size=16);vs=rng.uniform(.5,3,size=16)
    errors=[]
    for _ in range(32):
        q=rng.dirichlet(np.ones(10));mr=q@means;vr=q@sec-mr*mr
        a=rng.uniform(.5,2,size=16);b=rng.normal(size=16)
        mt=a*mr+b;vt=a*a*vr
        aa,bb,mm,vv=transfer(mt,vt,mr,vr,ms,vs)
        np.testing.assert_allclose(aa,a,atol=1e-12);np.testing.assert_allclose(bb,b,atol=1e-12)
        actual=core.corrected_moments(*[torch.from_numpy(z) for z in [mt,vt,mr,vr,ms,vs]])
        np.testing.assert_allclose(actual[0].numpy(),mm,atol=1e-12)
        np.testing.assert_allclose(actual[1].numpy(),vv,atol=1e-12)
        _,_,cm,cv=transfer(mr,vr,mr,vr,ms,vs)
        errors.append(distance(cm,cv,ms,vs,vs))
    return dict(trials=32,max_clean_false_update=max(errors),code_formula_parity=True)

@torch.inference_mode()
def probe_parity(ds,w,t):
    archive=np.load(adopted.M/'probes'/f'{ds}_shuffled.npz',allow_pickle=False)
    x,y,_=target(ds+'_resnet20','gaussian_noise',5)
    w.reset();largest=0.
    for at in range(0,192,64):
        ids=archive['indices'][at:at+64];inp=core.tensor_images(x[ids],ds)
        logits=w.predict(inp);saved=archive['warmup_logits'][at:at+64]
        np.testing.assert_allclose(logits.cpu().numpy(),saved,atol=2e-4,rtol=2e-4)
        assert np.array_equal(logits.argmax(1).cpu().numpy(),saved.argmax(1))
        largest=max(largest,float(abs(logits.cpu().numpy()-saved).max()))
        w.update(inp,logits)
    w.reset()
    return dict(batches=3,max_logit_error=largest,labels_identical=True,temperature=t)

def frozen():
    files=[Path(__file__),HERE/'protocol.json',Path(core.__file__),Path(sys.modules['balanced_warmup'].__file__),
           Path(adopted.__file__),adopted.M/'config.json',adopted.M/'package_manifest.json']
    files+=list(__import__('extra_baselines').OFFICIAL_FILES)
    for ds in P['datasets']:
        files.extend([core.DOWNLOADS/f'{ds}_resnet20.pt',core.prototype_path(ds,'resnet20')])
    manifest=dict(protocol=P,files={str(f.relative_to(ROOT)):sha(f) for f in files},adopted_identity=adopted.IDENTITY)
    path=OUT/'FROZEN.json'
    if path.exists():assert json.loads(path.read_text())==manifest
    else:atomic(path,manifest)
    return sha(path)

@torch.inference_mode()
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    queue=(OUT/'queue.lock').open('a');fcntl.flock(queue,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fp=frozen()
    if (OUT/'COMPLETE.json').exists():
        audit(fp);print('Already complete and audited',flush=True);return
    gpu=(ROOT/'results/note_paper_v1/gpu_0.lock').open('a');fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pids=subprocess.check_output(['nvidia-smi','--id=0','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    assert not pids,('GPU busy',pids)
    setup();torch.manual_seed(20261111)
    gate=synthetic_gate()
    atomic(OUT/'VALIDATION.json',dict(fingerprint=fp,synthetic=gate,environment=core.environment(),started=now()))
    for ds in P['datasets']:
        xclean,y,base=target(ds+'_resnet20','clean',0)
        rec,hist=schedule(y,base);assert len(rec)==150
        plan=OUT/f'{ds}_schedule.npz'
        values=dict(indices=np.stack([r['indices'] for r in rec]),priors=np.stack([r['prior'] for r in rec]),
                    anchors=np.array([r['anchor'] for r in rec]),seeds=np.array([r['seed'] for r in rec]),
                    levels=np.array([r['level'] for r in rec]),prefixes=np.stack(list(hist.values())),base=base)
        if plan.exists():
            with np.load(plan,allow_pickle=False) as z:
                for key,val in values.items():assert np.array_equal(z[key],val)
        else:save_npz(plan,**values)
        unique=np.unique(values['indices']);inv=np.full(len(y),-1,dtype=int);inv[unique]=np.arange(len(unique))
        net=core.load_backbone(ds,'resnet20').requires_grad_(False)
        initial_model_hash=state_hash(net)
        actual_layers=[n for n,m in net.named_modules() if isinstance(m,nn.BatchNorm2d)]
        assert P['layers']==[actual_layers[0],actual_layers[len(actual_layers)//2],actual_layers[-1]]
        prototypes=torch.load(core.prototype_path(ds,'resnet20'),map_location='cpu',weights_only=True)
        assert prototypes['checkpoint_sha256']==sha(core.DOWNLOADS/f'{ds}_resnet20.pt')
        w=adopted.BalancedWarmup(ds,'resnet20');temp=adopted.CFG['warmup_temperatures'][ds+'_resnet20']
        atomic(OUT/f'{ds}_PARITY.json',probe_parity(ds,w,temp))
        cache=OUT/f'{ds}_clean_moments.npz'
        if cache.exists():
            with np.load(cache,allow_pickle=False) as z:
                assert np.array_equal(z['indices'],unique)
                clean={n:z[f'L{i}'] for i,n in enumerate(P['layers'])}
        else:
            clean=collect(net,xclean,unique,ds)
            save_npz(cache,indices=unique,**{f'L{i}':clean[n] for i,n in enumerate(P['layers'])})
        cm={n:np.stack([clean[n][inv[r['indices']]].mean(0) for r in rec]) for n in P['layers']}
        src={}
        for n in P['layers']:
            mod=net.get_submodule(n);ps=prototypes['stats'][n]
            src[n]=(mod.running_mean.cpu().double().numpy(),mod.running_var.cpu().double().numpy(),
                    ps['mean'].double().numpy(),ps['second'].double().numpy())
        for domain in ['clean']+P['corruptions']:
            folder=OUT/f'{ds}__{domain}';folder.mkdir(exist_ok=True)
            if (folder/'COMPLETE.json').exists():
                check_cell(folder,fp);print('Reuse',folder.name,flush=True);continue
            start=time.time();atomic(OUT/'status.json',dict(stage='measuring',dataset=ds,domain=domain,updated=now()))
            if domain=='clean':x=xclean;tm=cm
            else:
                x,yt,bt=target(ds+'_resnet20',domain,5)
                assert np.array_equal(y,yt) and np.array_equal(base,bt)
                feature=collect(net,x,unique,ds)
                tm={n:np.stack([feature[n][inv[r['indices']]].mean(0) for r in rec]) for n in P['layers']}
                del feature
            logits=[];est=[]
            for seed in P['seeds']:
                w.reset()
                for at in range(0,1280,64):
                    inp=core.tensor_images(x[hist[seed][at:at+64]],ds);z=w.predict(inp);w.update(inp,z)
                memory=state_hash(w.model)
                for r in rec:
                    if r['seed']!=seed:continue
                    z=w.predict(core.tensor_images(x[r['indices']],ds))
                    q=core.estimate_prior(z/temp,64,'em')[0]
                    logits.append(z.cpu().numpy());est.append(q.cpu().double().numpy())
                assert state_hash(w.model)==memory,'Probe changed warmup memory'
            est=np.stack(est);logits=np.stack(logits);assert est.shape==values['priors'].shape
            rows=[];raw=dict(indices=values['indices'],labels=y[values['indices']],logits=logits,
                estimated_priors=est,true_priors=values['priors'],temperature=np.array(temp))
            for li,n in enumerate(P['layers']):
                raw[f'clean_L{li}']=cm[n];raw[f'target_L{li}']=tm[n]
                ms,vs,pmean,psecond=src[n]
                raw[f'source_mean_L{li}']=ms;raw[f'source_var_L{li}']=vs
                raw[f'class_mean_L{li}']=pmean;raw[f'class_second_L{li}']=psecond
                for j,r in enumerate(rec):
                    mc,vc=moment(cm[n][j]);mt,vt=moment(tm[n][j])
                    ast,bst,mst,vst=transfer(mt,vt,mc,vc,ms,vs)
                    for method in P['branches']:
                        if method=='source_bn':mr,vr=ms,vs
                        else:
                            q=(np.full(len(pmean),1/len(pmean)) if method=='uniform_reference' else
                               est[j] if method=='ccn_estimated' else values['priors'][j])
                            mr=q@pmean;vr=np.maximum(q@psecond-mr*mr,1e-8)
                        a,b,mm,vv=transfer(mt,vt,mr,vr,ms,vs)
                        alpha=P['alpha'];bm=(1-alpha)*ms+alpha*mm;bv=(1-alpha)*vs+alpha*vv
                        refbm=(1-alpha)*ms+alpha*mst;refbv=(1-alpha)*vs+alpha*vst
                        rows.append(dict(dataset=ds,domain=domain,severity=0 if domain=='clean' else 5,
                            seed=r['seed'],anchor=r['anchor'],level=r['level'],dominant=r['dominant'],classes=r['classes'],
                            layer=n,method=method,
                            clean_reference_error=distance(mr,vr,mc,vc,vs),
                            false_update=distance(bm,bv,ms,vs,vs),
                            paired_transfer_error=distance(mm,vv,mst,vst,vs),
                            paired_blended_error=distance(bm,bv,refbm,refbv,vs),
                            scale_error=float(np.sqrt(np.mean((a-ast)**2))),
                            offset_error=float(np.sqrt(np.sum((b-bst)**2)/np.sum(vs))),
                            paired_signal=distance(mst,vst,ms,vs,vs),
                            prior_l1=float(abs(est[j]-values['priors'][j]).sum())))
            assert len(rows)==1800 and state_hash(net)==initial_model_hash
            assert np.isfinite(logits).all() and np.isfinite(est).all()
            save_npz(folder/'measurements.npz',**raw);csvout(folder/'metrics.csv',rows)
            atomic(folder/'COMPLETE.json',dict(fingerprint=fp,rows=len(rows),batches=len(rec),
                files={n:sha(folder/n) for n in ['measurements.npz','metrics.csv']},
                seconds=time.time()-start,finished=now()))
            print(folder.name,'batches',len(rec),'seconds',round(time.time()-start,2),flush=True)
        del net,w,clean;torch.cuda.empty_cache()
    audit(fp)

def check_cell(folder,fp):
    m=json.loads((folder/'COMPLETE.json').read_text());assert m['fingerprint']==fp and m['batches']==150 and m['rows']==1800
    for n,h in m['files'].items():assert sha(folder/n)==h
    return m

def audit(fp):
    cells={}
    for ds in P['datasets']:
        for c in ['clean']+P['corruptions']:
            folder=OUT/f'{ds}__{c}';m=check_cell(folder,fp);cells[folder.name]=sha(folder/'COMPLETE.json')
    atomic(OUT/'COMPLETE.json',dict(complete=True,fingerprint=fp,domains=len(cells),batches=4800,
        metric_rows=57600,cells=cells,finished=now(),no_weights_or_source_calibration_changed=True))
    atomic(OUT/'status.json',dict(stage='complete',domains=32,batches=4800,finished=now()))
    print('COMPLETE',len(cells),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True,parents=True)
        atomic(OUT/f'failure_{os.getpid()}.json',dict(error=traceback.format_exc(),time=now()))
        raise
