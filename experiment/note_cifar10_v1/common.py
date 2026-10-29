import hashlib,json,os,random
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PKG=Path(__file__).resolve().parent
OUT=ROOT/'results/note_cifar10_v1'
CFG=json.loads((PKG/'protocol.json').read_text())
UPSTREAM=ROOT/'third_party/NOTE'
REFERENCE=ROOT/'results/paper_followup_v1/supplement'
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def ahash(x):return hashlib.sha256(np.asarray(x,dtype=np.int64).tobytes()).hexdigest()
def atomic(p,r):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(r,indent=2));t.replace(p)
def seed_all(s):
 import torch
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
def setup():
 import torch
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def key(j):return f"{j['corruption']}__{j['severity']}__{j['regime']}__{j['seed']}"
def jobs():
 clean=[dict(corruption='clean',severity=1,regime=r,seed=s) for r in CFG['regimes'] for s in CFG['seeds']]
 pilot=[dict(corruption=c,severity=5,regime=r,seed=s) for c in CFG['corruptions'] for s in CFG['seeds'] for r in ['shuffled','class_sorted']]
 extra=[dict(corruption=c,severity=v,regime=r,seed=s) for v in CFG['severities'] for c in CFG['corruptions'] for r in CFG['regimes'] for s in CFG['seeds'] if v!=5 or r=='moderate']
 return clean+pilot+extra
def hold():
 if (OUT/'USER_HOLD.json').exists():raise RuntimeError('NOTE user hold active')
def identity():
 p=OUT/'FROZEN.json';m=json.loads(p.read_text())
 for name,h in m['files'].items():assert sha(ROOT/name)==h,name
 return sha(p)
def metrics(pred,y):
 count=np.bincount(y,minlength=10);correct=np.bincount(y,weights=(pred==y),minlength=10)
 return dict(accuracy=float(np.mean(pred==y)),balanced_accuracy=float(np.mean(correct[count>0]/count[count>0])))
def verify(j,fingerprint):
 p=OUT/'conditions'/key(j);m=json.loads((p/'summary.json').read_text())
 assert m['complete'] and m['job']==j and m['fingerprint']==fingerprint
 assert sha(p/'predictions.npz')==m['raw_sha256']
 with np.load(p/'predictions.npz',allow_pickle=False) as z:
  assert ahash(z['indices'])==m['stream_sha256'] and ahash(z['labels'])==m['labels_sha256']
  assert np.isfinite(z['logits']).all() and z['logits'].shape==(m['samples'],10)
  assert np.array_equal(z['logits'].argmax(1),z['predictions'])
  for n,v in metrics(z['predictions'],z['labels']).items():assert abs(v-m['metrics'][n])<1e-12
 assert m['updates']==m['samples']//64
 return m
