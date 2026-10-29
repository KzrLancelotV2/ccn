import os,json,hashlib,random
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
ROOT=Path(__file__).resolve().parents[1];PKG=Path(__file__).resolve().parent;OUT=ROOT/'results/note_paper_v1';LOG=ROOT/'logs/note_paper_v1'
CFG=json.loads((PKG/'protocol.json').read_text())
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def ahash(x):return hashlib.sha256(np.asarray(x,dtype=np.int64).tobytes()).hexdigest()
def atomic(p,r):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.pending');t.write_text(json.dumps(r,indent=2));t.replace(p)
def save_pt(p,r):
 import torch
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.pending');torch.save(r,t);t.replace(p)
def save_npz(p,**r):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.pending')
 with t.open('wb') as f:np.savez_compressed(f,**r)
 t.replace(p)
def seed(s):
 import torch
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
def setup():
 import torch
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def hold():
 if (OUT/'USER_HOLD.json').exists():raise RuntimeError('NOTE paper user hold')
def profile(name):return CFG['profiles'][name]
def key(j):return '__'.join(str(j[k]) for k in sorted(j))
def source_dir(name):return OUT/'source'/name
def metrics(p,y):
 count=np.bincount(y);hit=np.bincount(y,weights=(p==y),minlength=len(count));return dict(accuracy=float(np.mean(p==y)),balanced_accuracy=float(np.mean(hit[count>0]/count[count>0])))
def source_identity():
 p=OUT/'SOURCE_FROZEN.json';m=json.loads(p.read_text())
 for rel,h in m['files'].items():assert sha(ROOT/rel)==h,rel
 return sha(p)
def eval_identity():
 p=OUT/'EVAL_FROZEN.json';m=json.loads(p.read_text());assert m['source_fingerprint']==source_identity()
 for rel,h in m['files'].items():assert sha(ROOT/rel)==h,rel
 return sha(p)
def source_complete(name):
 d=source_dir(name);m=json.loads((d/'COMPLETE.json').read_text());assert m['complete'] and m['source_fingerprint']==source_identity();assert sha(d/'model.pt')==m['model_sha256'];return m
def jobs():
 result=[];e=CFG['evaluation']
 for n in CFG['profiles']:
  vg=profile(n)['architecture']=='vgg16_bn'
  for c in ['clean']+e['corruptions']:
   for v in ([0] if c=='clean' else [5] if vg else e['severities']):
    for r in (['shuffled','class_sorted'] if vg else e['regimes']):
     for s in e['seeds']:result.append(dict(phase='main',profile=n,corruption=c,severity=v,regime=r,seed=s))
 for n in CFG['correlation']['profiles']:
  for c in CFG['correlation']['corruptions']:
   for d in CFG['correlation']['concentrations']:result.append(dict(phase='correlation',profile=n,corruption=c,severity=5,regime=f'dirichlet_{d:g}',seed=101))
 for n in CFG['transitions']['profiles']:
  for r in CFG['transitions']['regimes']:
   for s in CFG['transitions']['seeds']:
    for d in CFG['transitions']['directions']:result.append(dict(phase='transition',profile=n,regime=r,seed=s,direction=d))
 assert len(result)==2188 and len({key(j) for j in result})==2188
 return result
