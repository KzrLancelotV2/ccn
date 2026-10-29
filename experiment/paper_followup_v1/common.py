import os,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
PKG=Path(__file__).resolve().parent
OUT=ROOT/'results/paper_followup_v1'
CFG=json.loads((PKG/'protocol.json').read_text())
ARCHIVE=ROOT/'reference/ccn_final_output_v1'
def now():return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def atomic(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.pending');tmp.write_text(json.dumps(row,indent=2));tmp.replace(path)
def npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.pending')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(path)
def metrics(p,y):
    count=np.bincount(y);hit=np.bincount(y,weights=p==y,minlength=len(count))
    return dict(accuracy=float((p==y).mean()),balanced_accuracy=float(np.mean(hit[count>0]/count[count>0])))
def key(j):return '__'.join(str(j[k]) for k in sorted(j))
def path_for(phase,j):return OUT/phase/'conditions'/key(j)/'summary.json'
@lru_cache(maxsize=1)
def identity():
    f=json.loads((OUT/'FROZEN.json').read_text())
    for rel,d in f['files'].items():assert sha(ROOT/rel)==d,('changed dependency',rel)
    return sha(OUT/'FROZEN.json')
def verify(path,fingerprint=None):
    row=json.loads(Path(path).read_text());assert row['complete']
    if fingerprint:assert row['fingerprint']==fingerprint
    raw=Path(path).parent/'predictions.npz';assert sha(raw)==row['raw_sha256']
    with np.load(raw,allow_pickle=False) as a:
        assert len(a['indices'])==len(a['labels'])==sum(a['batch_sizes'])
        for n,m in row['metrics'].items():
            got=metrics(a[n],a['labels']);assert all(abs(m[k]-got[k])<1e-12 for k in got)
    return row
def save_result(phase,j,arrays,provenance=None,extra=None):
    path=path_for(phase,j);raw=path.parent/'predictions.npz';npz(raw,**arrays)
    names=[n for n in arrays if n not in ['labels','indices','batch_sizes','internal_priors','true_priors']]
    row=dict(complete=True,job=j,fingerprint=identity(),raw_sha256=sha(raw),
        metrics={n:metrics(arrays[n],arrays['labels']) for n in names},provenance=provenance or {},completed_utc=now(),**(extra or {}))
    atomic(path,row);verify(path,row['fingerprint']);return row
def clean_jobs():
    c=CFG['clean_tiny'];return [dict(method=m,regime=r,seed=s) for m in c['methods'] for r in c['regimes'] for s in c['seeds']]
def backbone_jobs():
    c=CFG['backbone'];return [dict(corruption=k,severity=5,regime=r,seed=s,kind=kind) for k in c['corruptions'] for r in c['regimes'] for s in c['seeds'] for kind in c['dispatch_bundles_per_stream']]
def feature_jobs():
    c=CFG['mechanism'];return [dict(dataset=d,corruption=k,regime=r,seed=101,severity=5) for d in c['datasets'] for k in c['feature_corruptions'] for r in c['regimes']]
def install_cifar():
    import sys
    sys.path.insert(0,str(ARCHIVE/'outputs/research'))
def setup():
    import torch
    torch.set_num_threads(2);torch.manual_seed(101);np.random.seed(101)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def preflight_hold():
    assert not (OUT/'USER_HOLD.json').exists(),'User hold'
