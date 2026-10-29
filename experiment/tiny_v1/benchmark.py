import argparse,json,time,gc,os
from src.normalization import output_em
from src.vision_study import stream_indices
from .common import *
from .ports import build,call

def jobs(method=None):
    result=[]
    for m in ([method] if method else CFG['methods']):
        # Clean is reported separately; all corrupted severities are included.
        for c in ['clean']+CFG['corruptions']:
            for s in ([0] if c=='clean' else CFG['evaluation']['severities']):
                for r in CFG['evaluation']['regimes']:
                    for seed_value in CFG['evaluation']['seeds']:
                        result.append(dict(method=m,corruption=c,severity=s,regime=r,seed=seed_value))
    return result
def key(j):return '__'.join(str(j[k]) for k in ('method','corruption','severity','regime','seed'))
def path_for(j):return OUT/'conditions'/key(j)/'summary.json'
def metrics(pred,y):
    counts=np.bincount(y,minlength=200);correct=np.bincount(y,weights=pred==y,minlength=200)
    return dict(accuracy=float(np.mean(pred==y)),balanced_accuracy=float(np.mean(correct[counts>0]/counts[counts>0])))
def expected(j):
    labels=np.asarray(inventory()['test_labels']);ids=stream_indices(labels,np.arange(len(labels)),j['regime'],j['seed']);return ids,labels[ids]
def verify(j,identity):
    path=path_for(j);row=json.loads(path.read_text());assert row['complete'] and row['job']==j and row['fingerprint']==identity
    raw=path.parent/'predictions.npz';assert sha(raw)==row['raw_sha256']
    ids,y=expected(j)
    with np.load(raw,allow_pickle=False) as a:
        assert np.array_equal(a['indices'],ids) and np.array_equal(a['labels'],y)
        assert a['logits'].shape==(len(y),200) and np.isfinite(a['logits']).all()
        assert np.array_equal(a['native'],a['logits'].argmax(-1))
        assert int(a['batch_sizes'].sum())==len(y) and np.all(a['batch_sizes'][:-1]==64)
        for name,m in row['metrics'].items():
            v=metrics(a[name],y)
            assert all(abs(v[k]-m[k])<1e-12 for k in v),(key(j),name)
    if j['method']=='ttn':assert row['ttn_sha256']==sha(CAL/'ttn.pt')
    return row

def run(j,identity):
    if path_for(j).exists():return verify(j,identity)
    data=target_data(j['corruption'],j['severity']);ids,y=expected(j)
    seed(j['seed']);p=build(j['method']);seed(j['seed']);preds={};zs=[];priors=[];sizes=[];start=time.time()
    for x,unused_labels in loader(data,ids):
        # Targets stay on CPU and are not passed to adapters, losses, or memory updates.
        out=call(p,x.cuda(non_blocking=True));z=out['native'].detach().cpu()
        assert z.shape==(len(x),200) and torch.isfinite(z).all()
        out['output_em']=output_em(z.double())
        for name,logits in out.items():
            assert torch.isfinite(logits).all();preds.setdefault(name,[]).append(logits.argmax(-1).cpu().numpy())
        zs.append(z.numpy());sizes.append(len(x))
        if j['method']=='ccn':priors.append(p.last_prior.cpu().numpy())
    values={name:np.concatenate(parts) for name,parts in preds.items()};path=path_for(j);raw=path.parent/'predictions.npz'
    save_npz(raw,indices=ids,labels=y,batch_sizes=np.asarray(sizes),logits=np.concatenate(zs),internal_priors=np.asarray(priors),**values)
    row=dict(job=j,complete=True,fingerprint=identity,raw_sha256=sha(raw),samples=len(y),stream_sha256=digest(ids),metrics={k:metrics(v,y) for k,v in values.items()},completed_utc=now(),pipeline_seconds=time.time()-start,timing_note='Concurrent pipeline wall time; NOT isolated inference latency',ttn_sha256=sha(CAL/'ttn.pt') if j['method']=='ttn' else None)
    atomic(path,row);del p;gc.collect();torch.cuda.empty_cache();return verify(j,identity)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--jobs',required=True);ap.add_argument('--worker',required=True);a=ap.parse_args();setup();frozen();identity=sha(OUT/'FROZEN.json')
    for j in json.loads(Path(a.jobs).read_text()):
        atomic(OUT/f'worker_{a.worker}.json',dict(pid=os.getpid(),job=j,state='running',updated_utc=now()))
        row=run(j,identity);print(json.dumps(dict(event='complete',key=key(j),metrics=row['metrics'])),flush=True)
    atomic(OUT/f'worker_{a.worker}.json',dict(pid=os.getpid(),state='complete',updated_utc=now()))

if __name__=='__main__':main()
