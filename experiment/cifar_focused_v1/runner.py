"""New native branches only; saved primary predictions/priors remain authoritative."""
import argparse,json,sys,time
import numpy as np
import torch
from .common import *
sys.path.insert(0,str(ARCHIVE/'outputs/research'))
from core import setup,obtain_predictor,corrupt_data,tensor_images,estimate_prior
from evaluate import indices_for
from balanced_warmup import BalancedWarmup
from src.vision_study import stream_indices
OLD_CFG=json.loads((ARCHIVE/'config.json').read_text())

def data(j):
    x,y=corrupt_data(j['dataset'],j['corruption'],j['severity']);base=indices_for(y,'test',0)
    if j['regime'].startswith('dirichlet_'):
        ids=correlated_order(y,base,j['seed'],float(j['regime'].split('_')[1]),256)
    else:ids=stream_indices(y,base,j['regime'],j['seed'])
    assert len(ids)==9000 and len(np.unique(ids))==9000
    return x,y,ids

def audited_old(path):
    row=json.loads(path.read_text());assert row['complete'];assert sha(row['raw_path'])==row['raw_sha256']
    with np.load(row['raw_path']) as z:a={k:z[k].copy() for k in z.files}
    assert ahash(a['indices'])==row['stream_sha256'] and ahash(a['labels'])==row['labels_sha256']
    for n,m in row['metrics'].items():assert abs(float((a[n]==a['labels']).mean())-m['accuracy'])<1e-12
    return row,a

def cached(j,ids,y):
    if j['batch_size']!=64 or j['regime'].startswith('dirichlet'):return {},{},{}
    key0=old_key(j);stored_key=key0.replace('__clean__0__','__clean__1__');base=ROOT/'results/ccn_final_output_v1'
    # Historical server filenames call clean severity1; the actual loader uses clean data.
    r,a=audited_old(base/'primary'/stored_key/'summary.json');s,b=audited_old(base/'ablations'/stored_key/'summary.json')
    assert np.array_equal(a['indices'],ids) and np.array_equal(a['labels'],y[ids])
    assert np.array_equal(b['indices'],ids) and np.array_equal(b['labels'],y[ids])
    provenance={'saved_primary':dict(path=str(base/'primary'/stored_key/'summary.json'),raw_sha256=r['raw_sha256']),
                'saved_native_controls':dict(path=str(base/'ablations'/stored_key/'summary.json'),raw_sha256=s['raw_sha256'])}
    a['reference_ccn']=b['no_output_em'];a['reference_hybrid']=b['hybrid_normalization_native'];a['reference_source']=b['source_normalization_native']
    extra={};manifest=json.loads((PKG/'reuse/manifest.json').read_text())
    if key0 in manifest['records']:
        meta=manifest['records'][key0];path=PKG/'reuse'/meta['file'];assert sha(path)==meta['sha256']
        assert abs(meta['source_temperature']-OLD_CFG['warmup_temperatures'][j['dataset']+'_resnet20'])<1e-10
        with np.load(path) as z:extra={k:z[k].copy() for k in z.files}
        assert np.array_equal(extra['indices'],ids) and np.array_equal(extra['labels'],y[ids])
        assert np.allclose(extra['internal_priors'],a['internal_priors'],rtol=2e-5,atol=2e-6)
        provenance['local_pilot']=meta
    return a,extra,provenance

def predict(p,images,q,mode='ccn',alpha=.5):
    p.configure(mode,len(images),q,alpha=alpha)
    logits=p.model(images)
    assert torch.isfinite(logits).all(),'Nonfinite normalized logits'
    return logits.argmax(-1).cpu().numpy()

def soft_prior(logits,temperature):
    probs=(logits/temperature).softmax(-1)
    return (probs.sum(0,keepdim=True)+1/probs.shape[-1])/(len(logits)+1)

@torch.inference_mode()
def run(j,p,w,identity):
    path=OUT/'conditions'/key(j)/'summary.json'
    if path.exists():return verify(path,identity)
    x,y,ids=data(j);a,extra,provenance=cached(j,ids,y);b=j['batch_size'];k=p.nclass
    tw=OLD_CFG['warmup_temperatures'][j['dataset']+'_resnet20'];th=OLD_CFG['hybrid_warmup_temperatures'][j['dataset']+'_resnet20']
    needed=list(j['variants']);reused={};results={}
    for name in needed:
        if name in extra:reused[name]=extra[name];results[name]=extra[name]
    outputs={name:[] for name in needed if name not in reused}
    for name in ('reference_ccn','reference_hybrid','reference_source'):
        if name in a:results[name]=a[name]
    if 'warmup_native' in extra:results['reference_warmup']=extra['warmup_native']
    needs_warm=not a or ('mean_prior' in outputs and 'mean_priors' not in extra)
    if needs_warm:w.reset()
    priors=[];truth=[];sizes=[];start=time.monotonic()
    for bi,at in enumerate(range(0,len(ids),b)):
        ix=ids[at:at+b];n=len(ix);images=tensor_images(x[ix],j['dataset']);warm=None
        if needs_warm:
            warm=w.predict(images);q=estimate_prior(warm/tw,n,'em')
            if a:torch.testing.assert_close(q,torch.as_tensor(a['internal_priors'][bi:bi+1],device='cuda'),rtol=2e-5,atol=2e-6)
        else:q=torch.as_tensor(a['internal_priors'][bi:bi+1],device='cuda')
        priors.append(q.cpu().numpy());truth.append(np.bincount(y[ix],minlength=k)/n);sizes.append(n)
        for name in outputs:
            v=q;alpha=.5;mode='ccn'
            if name=='no_calibration':v=torch.as_tensor(a['uncalibrated_internal_priors'][bi:bi+1],device='cuda')
            elif name=='mean_prior':
                v=torch.as_tensor(extra['mean_priors'][bi:bi+1],device='cuda') if 'mean_priors' in extra else soft_prior(warm,tw)
            elif name=='uniform_prior':v=images.new_full((1,k),1/k)
            elif name=='simple_mix':mode='mix'
            elif name=='hybrid_warmup':
                p.configure('hybrid',n,images.new_full((1,k),1/k));z=p.model(images);v=estimate_prior(z/th,n,'em')
            elif name.startswith('alpha_'):alpha=float(name.split('_')[1])
            elif name=='matched_hybrid':mode='hybrid'
            elif name=='warmup_only':
                outputs[name].append(warm.argmax(-1).cpu().numpy());continue
            elif name!='ccn':raise ValueError(name)
            outputs[name].append(predict(p,images,v,mode,alpha))
        if needs_warm:w.update(images,warm)
    results.update({name:np.concatenate(values) for name,values in outputs.items()})
    raw=path.parent/'predictions.npz';q=np.concatenate(priors);qt=np.stack(truth)
    save_npz(raw,indices=ids,labels=y[ids],batch_sizes=np.asarray(sizes),internal_priors=q,true_priors=qt,**results)
    row=dict(job=j,complete=True,fingerprint=identity,raw_path=str(raw),raw_sha256=sha(raw),stream_sha256=ahash(ids),labels_sha256=ahash(y[ids]),
             metrics={name:metric(pred,y[ids]) for name,pred in results.items()},reused_variants=list(reused),provenance=provenance,
             prior_tv_mean=float(np.mean(np.abs(q-qt).sum(1)/2)),composition=composition(y[ids],b),samples=len(ids),wall_seconds=time.monotonic()-start,
             timing_note='Shared/concurrent branch evaluation, not isolated latency',completed_utc=now())
    atomic(path,row);return verify(path,identity)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--jobs',required=True);ap.add_argument('--worker',required=True);args=ap.parse_args()
    setup();torch.use_deterministic_algorithms(True);identity=frozen();models={}
    for j in json.loads(Path(args.jobs).read_text()):
        if (OUT/'USER_HOLD.json').exists():raise RuntimeError('Focused study user hold active')
        if j['dataset'] not in models:
            p=obtain_predictor(j['dataset'],'resnet20');p.model.requires_grad_(False)
            models[j['dataset']]=(p,BalancedWarmup(j['dataset'],'resnet20'))
        atomic(OUT/f'worker_{args.worker}.json',dict(pid=os.getpid(),job=j,state='running',updated_utc=now()))
        r=run(j,*models[j['dataset']],identity);print(json.dumps(dict(event='complete',key=key(j),reused=r['reused_variants'],metrics=r['metrics'])),flush=True)
    atomic(OUT/f'worker_{args.worker}.json',dict(pid=os.getpid(),state='complete',updated_utc=now()))

if __name__=='__main__':main()
