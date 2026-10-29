"""Immutable stream evidence and raw-output audit, independent of GPU execution."""
import csv
from functools import lru_cache
from .common import *

READOUTS=('note','note_output_em','iabn_source','iabn_source_output_em')
REFERENCE=ROOT/'results/paper_followup_v1/supplement/cifar_native_per_condition.csv'

def directory(j):return OUT/'conditions'/key(j)

def segments(j):
 cs=list(CFG['transitions']['corruptions'])
 if j['direction']=='reverse':cs.reverse()
 return ['clean']+cs+['clean']

def control_job(j,c):return dict(phase='main',profile=j['profile'],corruption=c,severity=0 if c=='clean' else 5,regime=j['regime'],seed=j['seed'])

@lru_cache(maxsize=1)
def references():
 assert sha(REFERENCE)=='2d9489362a319a5c8abeb3586abe8fb531aec0edace07d97eb856bf830740a48'
 out={}
 for r in csv.DictReader(REFERENCE.open()):
  if r['architecture']!='resnet20':continue
  k=(r['dataset'],r['corruption'],int(r['severity']),r['regime'],int(r['seed']))
  out.setdefault(k,[]).append(r)
 assert len(out)==1368 and all(len(v)==10 for v in out.values())
 return out

def baseline(j):
 if j['phase']!='main' or profile(j['profile'])['architecture']!='resnet20':return []
 return references()[(profile(j['profile'])['dataset'],j['corruption'],1 if j['corruption']=='clean' else j['severity'],j['regime'],j['seed'])]

def other_stream_path(j):
 if j['phase']!='main':return None
 if j['profile']=='tiny_resnet18':
  if j['corruption']=='clean':return ROOT/'results/paper_followup_v1/clean/conditions'/f"source__{j['regime']}__{j['seed']}"/'summary.json'
  return ROOT/'results/tiny_v1/conditions'/f"source__{j['corruption']}__{j['severity']}__{j['regime']}__{j['seed']}"/'summary.json'
 if j['profile']=='cifar10_vgg16_bn' and j['corruption']!='clean':
  return ROOT/'results/vgg_backbone_v1/backbone/conditions'/f"{j['corruption']}__ccn_bundle__{j['regime']}__{j['seed']}__5"/'summary.json'
 return None

def match_other_stream(j,ids,y):
 p=other_stream_path(j)
 if p is None:return
 r=json.loads(p.read_text());raw=p.parent/'predictions.npz';assert r['complete'] and sha(raw)==r['raw_sha256']
 with np.load(raw,allow_pickle=False) as z:assert np.array_equal(ids,z['indices']) and np.array_equal(y,z['labels'])

def arrays_valid(z,m,classes):
 y=z['labels'];ids=z['indices'];assert y.ndim==ids.ndim==1 and len(y)==m['samples']
 assert ahash(ids)==m['stream_sha256'] and ahash(y)==m['labels_sha256']
 assert np.all((y>=0)&(y<classes)) and len(np.unique(ids))==len(ids)
 for n in ['note','iabn_source']:
  logits=z[n+'_logits'];assert logits.shape==(len(y),classes) and np.isfinite(logits).all()
  assert np.array_equal(logits.argmax(1),z[n])
 for n in READOUTS:
  pred=z[n];assert pred.shape==y.shape and np.all((pred>=0)&(pred<classes))
  for k,v in metrics(pred,y).items():assert abs(v-m['metrics'][n][k])<1e-12,(n,k)
 assert np.array_equal(z['batch_sizes'],np.minimum(64,np.arange(len(y),0,-64)))
 assert z['memory_occupancies'].shape==(len(z['batch_sizes']),classes)
 assert np.all(z['memory_occupancies'].sum(1)==64)

def verify(j,fp,check_stream=True,check_em=False):
 d=directory(j);m=json.loads((d/'summary.json').read_text());assert m['complete'] and m['job']==j and m['fingerprint']==fp
 sm=source_complete(j['profile']);assert m['model_sha256']==sm['model_sha256']
 assert sha(d/'predictions.npz')==m['raw_sha256'];classes=profile(j['profile'])['classes']
 with np.load(d/'predictions.npz',allow_pickle=False) as z:
  count=0
  names=segments(j) if j['phase']=='transition' else [j['corruption']]
  for i,c in enumerate(names):
   a={k[len(str(i))+1:]:z[k] for k in z.files if k.startswith(str(i)+'_')} if j['phase']=='transition' else {k:z[k] for k in z.files}
   r=m['segments'][i] if j['phase']=='transition' else m;arrays_valid(a,r,classes);count+=r['samples']
   if check_stream:
    from .data import ordered
    _,y,ids=ordered(j['profile'],c,0 if c=='clean' else 5 if j['phase']=='transition' else j['severity'],j['regime'],j['seed'])
    assert np.array_equal(ids,a['indices']) and np.array_equal(y[ids],a['labels'])
   if check_em:
    import torch
    from src.normalization import output_em
    for n in ['note','iabn_source']:
     zz=torch.from_numpy(a[n+'_logits']).double();pred=torch.cat([output_em(zz[t:t+64]).argmax(1) for t in range(0,len(zz),64)]).numpy()
     assert np.array_equal(pred,a[n+'_output_em']),n
   for b in baseline(j):assert b['stream_sha256']==r['stream_sha256']
   if check_stream:match_other_stream(j,a['indices'],a['labels'])
   if j['phase']=='transition':
    cj=control_job(j,c);cm=verify(cj,fp,check_stream=False)
    assert r['reset_raw_sha256']==cm['raw_sha256']
    with np.load(directory(cj)/'predictions.npz',allow_pickle=False) as cz:
     assert np.array_equal(a['indices'],cz['indices']) and np.array_equal(a['labels'],cz['labels'])
     for n in READOUTS:
      assert np.array_equal(a['reset_'+n],cz[n])
      if i==0:assert np.array_equal(a[n],cz[n]),'First clean must replay exactly'
   assert r['updates_after']==count//64
  assert m['updates']==count//64 and m['samples']==count
 return m
