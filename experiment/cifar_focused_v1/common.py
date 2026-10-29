import hashlib,json,os
from pathlib import Path
from datetime import datetime,timezone
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PKG=Path(__file__).resolve().parent
OUT=ROOT/'results/cifar_focused_v1'
ARCHIVE=ROOT/'reference/ccn_final_output_v1'
CFG=json.loads((PKG/'protocol.json').read_text())

def now():return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def ahash(a):return hashlib.sha256(np.asarray(a,dtype=np.int64).tobytes()).hexdigest()
def atomic(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.pending');tmp.write_text(json.dumps(row,indent=2));tmp.replace(path)
def save_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.pending.npz');np.savez_compressed(tmp,**arrays);tmp.replace(path)
def code_hashes():return {str(p.relative_to(ROOT)):sha(p) for p in sorted(PKG.glob('*.py'))+sorted(PKG.glob('*.json'))}
def key(j):return '__'.join(str(j[k]) for k in ('phase','dataset','corruption','severity','regime','seed','batch_size'))
def old_key(j):return '__'.join(str(j[k]) for k in ('dataset','architecture','corruption','severity','regime','seed'))
def metric(pred,y):
    c=np.bincount(y);h=np.bincount(y,weights=pred==y,minlength=len(c))
    return dict(accuracy=float(np.mean(pred==y)),balanced_accuracy=float(np.mean(h[c>0]/c[c>0])))
def matrix():
    jobs=[]
    def add(phase,ds,c,regime,seed,b,variants):
        jobs.append(dict(phase=phase,dataset=ds,architecture='resnet20',corruption=c,severity=0 if c=='clean' else 5,regime=regime,seed=seed,batch_size=b,variants=variants))
    for ds in CFG['datasets']:
        for c in CFG['corruptions']+['clean']:
            for r in CFG['core']['regimes']:
                for seed in CFG['core']['seeds']:add('core',ds,c,r,seed,64,CFG['core']['variants'])
    s=CFG['sensitivity']
    for ds in CFG['datasets']:
        for c in s['corruptions']:
            for r in s['regimes']:
                add('alpha',ds,c,r,101,64,[f'alpha_{a:g}' for a in s['alpha']])
                for b in s['batch_sizes']:add('batch',ds,c,r,101,b,s['branches'])
            for d in s['dirichlet_concentrations']:add('correlation',ds,c,f'dirichlet_{d:g}',101,64,s['branches'])
    assert sum(len(j['variants']) for j in jobs)==1152
    return jobs

def correlated_order(labels,base,seed,concentration,block_size=256):
    """Fixed global counts; probability vector redrawn only at block boundaries."""
    rng=np.random.default_rng(seed);classes=np.unique(labels[base])
    pools=[rng.permutation(base[labels[base]==c]) for c in classes]
    at=np.zeros(len(classes),dtype=int);remaining=np.array([len(p) for p in pools]);order=[]
    while remaining.sum():
        p=rng.dirichlet(np.full(len(classes),concentration))
        for _ in range(min(block_size,int(remaining.sum()))):
            w=p*(remaining>0)
            if w.sum()<1e-300:w=(remaining>0).astype(float)
            ci=int(rng.choice(len(classes),p=w/w.sum()));order.append(pools[ci][at[ci]])
            at[ci]+=1;remaining[ci]-=1
    result=np.asarray(order,dtype=np.int64)
    assert np.array_equal(np.sort(result),np.sort(base))
    return result

def composition(labels,b):
    k=int(labels.max()+1);rows=[]
    for at in range(0,len(labels),b):
        y=labels[at:at+b];q=np.bincount(y,minlength=k)/len(y)
        rows.append(dict(size=len(y),dominant_fraction=float(q.max()),classes=int((q>0).sum()),entropy=float(-(q[q>0]*np.log(q[q>0])).sum())))
    return dict(batches=len(rows),mean_dominant_fraction=float(np.mean([r['dominant_fraction'] for r in rows])),mean_classes=float(np.mean([r['classes'] for r in rows])),mean_entropy=float(np.mean([r['entropy'] for r in rows])),class_counts=np.bincount(labels,minlength=k).tolist())

def frozen():
    f=OUT/'FROZEN.json';row=json.loads(f.read_text());assert row['code']==code_hashes(),'Frozen focused-study code changed'
    for rel,digest in row['dependencies'].items():assert sha(ROOT/rel)==digest,rel
    return sha(f)

def verify(path,identity=None):
    r=json.loads(Path(path).read_text());assert r['complete']
    if identity is not None:assert r['fingerprint']==identity
    raw=Path(r['raw_path']);assert sha(raw)==r['raw_sha256']
    with np.load(raw) as a:
        assert ahash(a['indices'])==r['stream_sha256'];assert ahash(a['labels'])==r['labels_sha256']
        assert int(a['batch_sizes'].sum())==len(a['labels'])
        assert set(r['job']['variants']).issubset(a.files)
        for name,m in r['metrics'].items():
            got=metric(a[name],a['labels'])
            for field in got:assert abs(got[field]-m[field])<1e-12
    return r
