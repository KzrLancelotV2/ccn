import json, os, sys, hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
from note_paper_v1.common import atomic, save_npz, sha, ahash, now, setup, seed, metrics

ROOT=Path(__file__).resolve().parents[1]; PKG=Path(__file__).resolve().parent
OUT=ROOT/'results/prior_transition_v1'; LOG=ROOT/'logs/prior_transition_v1'
ARCHIVE=ROOT/'reference/ccn_final_output_v1'; CFG=json.loads((PKG/'protocol.json').read_text())
N=CFG['stream']['phase_images']; B=64

def key(j): return '__'.join(str(j[k]) for k in sorted(j))
def directory(j): return OUT/'conditions'/key(j)
def names(j): return ['ccn','matched_hybrid','balanced_bn','source'] if j['group']=='ccn_bundle' else [j['group']]
def jobs():
    return [dict(dataset=d,corruption=c,seed=s,group=g) for d in CFG['datasets'] for c in CFG['corruptions'] for s in CFG['seeds'] for g in CFG['groups']]
def hold():
    if (OUT/'USER_HOLD.json').exists(): raise RuntimeError('User hold')
def install():
    sys.path.insert(0,str(ARCHIVE/'outputs/research'))
    import core
    return core

def allocate(total,k,rng):
    a=np.full(k,total//k,dtype=np.int64); a[rng.permutation(k)[:total%k]]+=1
    return a

def construct(y,base,s):
    """Finite pool, no duplicate identities, exact group totals per phase."""
    rng=np.random.default_rng(810000+s); classes=np.unique(y[base]); k=len(classes)
    assert np.array_equal(classes,np.arange(k)) and k%2==0
    groups=rng.permutation(k); ga=groups[:k//2]; gb=groups[k//2:]
    pools=[rng.permutation(base[y[base]==c]) for c in classes]; used=np.zeros(k,dtype=int)
    ids=[]; counts=[]
    for mass in CFG['stream']['group_A_mass']:
        a=int(round(N*mass)); count=np.zeros(k,dtype=int)
        count[ga]=allocate(a,k//2,rng); count[gb]=allocate(N-a,k//2,rng)
        part=[]
        for c in classes:
            stop=used[c]+count[c]; assert stop<=len(pools[c]),'Held-out class pool exhausted'
            part.extend(pools[c][used[c]:stop]); used[c]=stop
        ids.append(rng.permutation(part)); counts.append(count)
    ids=np.asarray(ids,dtype=np.int64); labels=y[ids]
    assert ids.shape==(3,N) and len(np.unique(ids))==3*N
    assert set(ids.ravel()).issubset(set(base))
    return dict(indices=ids,labels=labels,group_A=ga,phase_class_counts=np.asarray(counts))

def stream(ds,s):
    p=OUT/'streams'/f'{ds}_{s}.npz'
    with np.load(p,allow_pickle=False) as z: return {n:z[n].copy() for n in z.files}

@lru_cache(maxsize=1)
def identity():
    p=OUT/'FROZEN.json'; f=json.loads(p.read_text())
    for rel,h in f['files'].items(): assert sha(ROOT/rel)==h,rel
    return sha(p)

def measurements(a,ns):
    y=a['labels']; out={}
    for n in ns:
        out[n]=[]
        for phase in range(3):
            c=a['continuous_'+n][phase]; r=a['reset_'+n][phase]; yy=y[phase]
            row=dict(phase=phase,continuous=metrics(c,yy),reset=metrics(r,yy),difference_pp=100*float(np.mean(c==yy)-np.mean(r==yy)))
            row['first5_accuracy']=float(np.mean(c[:5*B]==yy[:5*B])); row['last5_accuracy']=float(np.mean(c[-5*B:]==yy[-5*B:]))
            row['windows']=[dict(start_batch=lo//B,continuous=float(np.mean(c[lo:lo+5*B]==yy[lo:lo+5*B])),reset=float(np.mean(r[lo:lo+5*B]==yy[lo:lo+5*B]))) for lo in range(0,N,5*B)]
            out[n].append(row)
    return out

def verify(j,fp):
    p=directory(j); m=json.loads((p/'summary.json').read_text())
    assert m['complete'] and m['fingerprint']==fp and m['job']==j and sha(p/'predictions.npz')==m['raw_sha256']
    with np.load(p/'predictions.npz',allow_pickle=False) as z: a={n:z[n].copy() for n in z.files}
    st=stream(j['dataset'],j['seed'])
    for n,v in st.items(): assert np.array_equal(a[n],v),n
    for n in names(j):
        for mode in ['continuous','reset']:
            v=a[mode+'_'+n]; assert v.shape==(3,N) and np.issubdtype(v.dtype,np.integer) and np.all((v>=0)&(v<=a['labels'].max()))
        assert np.array_equal(a['continuous_'+n][0],a['reset_'+n][0])
    assert measurements(a,names(j))==m['metrics']
    if j['group']=='ccn_bundle':
        for mode in ['continuous','reset']:
            q=a[mode+'_priors']; assert q.shape==(3,N//B,int(a['labels'].max()+1)) and np.isfinite(q).all() and np.all(q>=0)
            np.testing.assert_allclose(q.sum(-1),1,atol=1e-5)
        assert np.array_equal(a['continuous_source'],a['reset_source'])
    for i in [1,2]: assert m['boundaries'][i]['before']==m['boundaries'][i-1]['after']
    return m

def prepare():
    """CPU-only construction and checks; no model inference."""
    core=install(); from evaluate import indices_for
    rows=[]
    for ds in CFG['datasets']:
        _,y=core.clean_data(ds); base=indices_for(y,'test',0)
        assert len(base)==len(np.unique(base))==9000
        for s in CFG['seeds']:
            a=construct(y,base,s); assert all(np.array_equal(a[n],v) for n,v in construct(y,base,s).items())
            save_npz(OUT/'streams'/f'{ds}_{s}.npz',**a)
            rows.append(dict(dataset=ds,seed=s,unique_images=3*N,phase_class_counts=a['phase_class_counts'].tolist(),indices_sha256=ahash(a['indices'])))
    atomic(OUT/'CPU_PREFLIGHT.json',dict(passed=True,protocol_sha256=sha(PKG/'protocol.json'),rows=rows,completed_utc=now()))

if __name__=='__main__': prepare()
