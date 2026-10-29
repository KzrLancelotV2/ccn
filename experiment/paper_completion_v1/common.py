import os,json,sys,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
from note_paper_v1.common import sha,ahash,atomic,save_npz,save_pt,now,seed,setup,metrics
ROOT=Path(__file__).resolve().parents[1];PKG=Path(__file__).resolve().parent;OUT=ROOT/'results/paper_completion_v1';LOG=ROOT/'logs/paper_completion_v1';ARCHIVE=ROOT/'reference/ccn_final_output_v1'
CFG=json.loads((PKG/'protocol.json').read_text())

def install():
 sys.path.insert(0,str(ARCHIVE/'outputs/research'))
 import core
 return core

def hold():
 if (OUT/'USER_HOLD.json').exists():raise RuntimeError('Paper-completion user hold')

def key(j):return '__'.join(str(j[k]) for k in sorted(j))
def directory(j):return OUT/'conditions'/key(j)
def variants():return [f'n{n}_s{s}' for s in CFG['moment_budget']['subset_seeds'] for n in CFG['moment_budget']['samples_per_class']]

def jobs():
 js=[]
 for d in CFG['datasets']:
  for c in CFG['corruptions']+['clean']:
   for r in CFG['regimes']:
    for s in CFG['seeds']:js.append(dict(phase='decomposition',dataset=d,corruption=c,regime=r,seed=s))
 for d in CFG['datasets']:
  for c in CFG['families']:
   for r in CFG['regimes']:js.append(dict(phase='moment_budget',dataset=d,corruption=c,regime=r,seed=101))
 for d in CFG['datasets']:
  for r in CFG['regimes']:
   for s in CFG['seeds']:
    for g in CFG['mixed']['groups']:js.append(dict(phase='mixed',dataset=d,regime=r,seed=s,group=g))
 assert len(js)==328 and len({key(j) for j in js})==328;return js

def assignment(n,s):
 rng=np.random.default_rng(900000+s);a=[]
 for start in range(0,n,64):
  count=min(64,n-start);assert count%4==0;a.extend(rng.permutation(np.tile(np.arange(4),count//4)))
 return np.asarray(a,dtype=np.int64)

def select_subsets(ids,y):
 result={}
 for s in CFG['moment_budget']['subset_seeds']:
  rng=np.random.default_rng(s);pools=[rng.permutation(ids[y[ids]==k]) for k in np.unique(y)]
  assert all(len(p)==200 for p in pools)
  for n in CFG['moment_budget']['samples_per_class']:result[f'n{n}_s{s}']=np.concatenate([p[:n] for p in pools])
 return result

@lru_cache(maxsize=1)
def identity():
 p=OUT/'FROZEN.json';m=json.loads(p.read_text())
 for rel,h in m['files'].items():assert sha(ROOT/rel)==h,rel
 return sha(p)

def source_record(ds):
 p=OUT/'source'/ds/'COMPLETE.json';m=json.loads(p.read_text());assert m['complete'] and m['fingerprint']==identity()
 for n,h in m['files'].items():assert sha(p.parent/n)==h
 return m

def saved(j):
 from cifar_focused_v1.runner import audited_old
 c=j['corruption'];v=1 if c=='clean' else 5;k=f"{j['dataset']}__resnet20__{c}__{v}__{j['regime']}__{j['seed']}";base=ROOT/'results/ccn_final_output_v1'
 a,x=audited_old(base/'primary'/k/'summary.json');b,y=audited_old(base/'ablations'/k/'summary.json')
 assert np.array_equal(x['indices'],y['indices']) and np.array_equal(x['labels'],y['labels'])
 values={n:y[k] for n,k in [('reference_ccn','no_output_em'),('reference_hybrid','hybrid_normalization_native'),('reference_source','source_normalization_native')]}
 return x['indices'],x['labels'],x['internal_priors'],values,dict(primary_raw_sha256=a['raw_sha256'],ablations_raw_sha256=b['raw_sha256'])

def verify(j,fp,full=False):
 p=directory(j);m=json.loads((p/'summary.json').read_text());assert m['complete'] and m['job']==j and m['fingerprint']==fp and sha(p/'predictions.npz')==m['raw_sha256']
 with np.load(p/'predictions.npz',allow_pickle=False) as z:
  y=z['labels'];ids=z['indices'];assert len(y)==len(ids)==9000 and len(np.unique(ids))==9000
  assert ahash(ids)==m['stream_sha256'] and ahash(y)==m['labels_sha256'];assert np.array_equal(z['batch_sizes'],np.minimum(64,np.arange(9000,0,-64)))
  for n,v in m['metrics'].items():
   assert z[n].shape==y.shape and np.all((z[n]>=0)&(z[n]<int(y.max()+1)))
   for k,got in metrics(z[n],y).items():assert abs(got-v[k])<1e-12,(n,k)
  if j['phase']=='mixed':
   assert np.array_equal(z['corruption_assignment'],assignment(9000,j['seed']))
   if full:
    from .mixed import controls
    ci,cy,rr,_=controls(j);assert np.array_equal(ci,ids) and np.array_equal(cy,y)
    for n,pred in rr.items():assert np.array_equal(z['homogeneous_'+n],pred)
  else:
   assert np.isfinite(z['internal_priors']).all() and z['internal_priors'].shape==(141,int(y.max()+1))
   if full:
    ci,cy,q,rr,_=saved(j);assert np.array_equal(ci,ids) and np.array_equal(cy,y) and np.array_equal(q,z['internal_priors'])
    for n,pred in rr.items():assert np.array_equal(z[n],pred)
   if j['phase']=='moment_budget':assert m['source_preparation_sha256']==sha(OUT/'source'/j['dataset']/'COMPLETE.json');source_record(j['dataset'])
 return m

def finish(j,arrays,provenance,**extra):
 p=directory(j);save_npz(p/'predictions.npz',**arrays);exclude={'indices','labels','internal_priors','batch_sizes','corruption_assignment'}
 m=dict(complete=True,job=j,fingerprint=identity(),raw_sha256=sha(p/'predictions.npz'),stream_sha256=ahash(arrays['indices']),labels_sha256=ahash(arrays['labels']),metrics={n:metrics(v,arrays['labels']) for n,v in arrays.items() if n not in exclude},provenance=provenance,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],completed_utc=now(),**extra)
 atomic(p/'summary.json',m);verify(j,identity());return m
