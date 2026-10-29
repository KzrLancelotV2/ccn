import json,hashlib,os
from pathlib import Path
import numpy as np
from transition_robustness_v1 import common as old
from transition_robustness_v1.common import ROOT,OUT,CFG,STATELESS,BUNDLE,now,sha,ahash,atomic,save,hold,segments,key,jobs,control_key
PKG=Path(__file__).resolve().parent
AMEND=OUT/'a100_reference_amendment_v2'
GRAD=['tent','eata','tribe']
CASE_FIELDS=['dataset','regime','seed','group']
def case_key(j):return '__'.join(str(j[k]) for k in CASE_FIELDS)
def cases():return [dict(dataset=d,regime=r,seed=s,group=g) for g in GRAD for d in CFG['datasets'] for r in CFG['regimes'] for s in CFG['seeds']]
def lock():return json.loads((AMEND/'LOCK.json').read_text())
def fingerprint():
 f=lock();assert old.fingerprint()==f['original_fingerprint']
 for rel,h in f['files'].items():assert sha(ROOT/rel)==h,rel
 for rel,h in f['preserved_files'].items():assert sha(ROOT/rel)==h,rel
 return sha(AMEND/'LOCK.json')
def reference_dir(j,c):return AMEND/'reset_controls'/case_key(j)/c

def verify_reference(j,c,identity):
 d=reference_dir(j,c);m=json.loads((d/'summary.json').read_text());raw=d/'predictions.npz'
 assert m['complete'] and m['fingerprint']==identity and m['case']==j and m['corruption']==c
 assert m['physical_gpu']==lock()['owners'][case_key(j)] and sha(raw)==m['raw_sha256']
 a,legacy=old.control(j['dataset'],c,j['regime'],j['seed'])
 with np.load(raw,allow_pickle=False) as z:
  np.testing.assert_array_equal(z['indices'],a['indices']);np.testing.assert_array_equal(z['labels'],a['labels'])
  pred=z['predictions'].copy();assert pred.shape==(9000,)
  assert abs(float(np.mean(pred==a['labels']))-m['accuracy'])<1e-12
 if c=='clean':assert m['original_port_exact']
 return pred,m

def control(ds,c,reg,s,methods=None):
 a,m=old.control(ds,c,reg,s);m=dict(m,accuracy=dict(m['accuracy']))
 identity=sha(AMEND/'LOCK.json')
 for method in (GRAD if methods is None else [n for n in methods if n in GRAD]):
  j=dict(dataset=ds,regime=reg,seed=s,group=method);pred,ref=verify_reference(j,c,identity)
  a[method]=pred;m['accuracy'][method]=ref['accuracy']
 return a,m

def verify(j,identity):
 d=OUT/'conditions'/key(j);m=json.loads((d/'summary.json').read_text());f=lock()
 if key(j) in f['preserved_jobs']:
  # Never reinterpret or relabel previously completed sequence artifacts.
  return old.verify(j,f['original_fingerprint'])
 assert m['complete'] and m['job']==j and m['fingerprint']==identity
 assert sha(d/'predictions.npz')==m['raw_sha256']
 names=BUNDLE if j['group']=='ccn_bundle' else [j['group']]
 with np.load(d/'predictions.npz',allow_pickle=False) as z:
  assert z['indices'].shape==z['labels'].shape==(6,9000)
  for si,c in enumerate(segments(j['direction'])):
   a,ref=control(j['dataset'],c,j['regime'],j['seed'],names)
   np.testing.assert_array_equal(z['indices'][si],a['indices']);np.testing.assert_array_equal(z['labels'][si],a['labels'])
   for n in names:
    assert z[n].shape==(6,9000)
    assert abs(float(np.mean(z[n][si]==a['labels']))-m['segments'][si]['accuracy'][n])<1e-12
    assert abs(ref['accuracy'][n]-m['segments'][si]['reset_accuracy'][n])<1e-12
    if si==0:np.testing.assert_array_equal(z[n][si],a[n])
 assert m['first_clean_exact_replay']
 assert all(m['boundaries'][i]['before']==m['boundaries'][i-1]['after'] for i in range(1,6))
 return m
