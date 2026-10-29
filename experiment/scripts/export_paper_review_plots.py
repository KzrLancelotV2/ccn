"""CPU-only compact export of already completed figure evidence."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
ROOT=Path.cwd(); OUT=ROOT/'results/paper_review_plots_v1';OUT.mkdir(parents=True,exist_ok=True)
from note_paper_v1.common import sha,atomic
from paper_completion_v1.common import saved
from cifar_focused_v1.common import matrix,key,verify,OUT as FOCUSED
feature=[];sources={}
for p in sorted((ROOT/'results/paper_followup_v1/mechanism/features').glob('*/summary.json')):
    m=json.loads(p.read_text());assert m['complete'] and m['prediction_mismatches']==0
    assert sha(p.parent/'moments.npz')==m['raw_sha256'];sources[str(p.relative_to(ROOT))]=sha(p)
    feature.extend(dict(**m['job'],**r) for r in m['records'])
assert len(feature)==288
orders=[]
for ds in ['cifar10','cifar100']:
    for reg in ['shuffled','dirichlet_1','dirichlet_0.1','class_sorted']:
        if reg.startswith('dirichlet'):
            j=next(j for j in matrix() if j['phase']=='correlation' and j['dataset']==ds and j['corruption']=='gaussian_noise' and j['regime']==reg)
            p=FOCUSED/'conditions'/key(j)/'summary.json';m=verify(p);sources[str(p.relative_to(ROOT))]=sha(p)
            with np.load(m['raw_path'],allow_pickle=False) as a:ids=a['indices'].copy();y=a['labels'].copy()
        else:
            ids,y,_,_,meta=saved(dict(dataset=ds,corruption='gaussian_noise',regime=reg,seed=101));sources[f'{ds}_{reg}_saved_raw']=meta
        counts=np.stack([np.bincount(y[i:i+64],minlength=int(y.max()+1)) for i in range(0,len(y),64)])
        orders.append(dict(dataset=ds,regime=reg,seed=101,indices_sha256=hashlib.sha256(ids.astype(np.int64).tobytes()).hexdigest(),batch_counts=counts.tolist(),class_totals=np.bincount(y).tolist()))
    local=[r for r in orders if r['dataset']==ds];assert all(r['class_totals']==local[0]['class_totals'] for r in local)
atomic(OUT/'evidence.json',dict(feature_records=feature,orders=orders,sources=sources,cpu_only=True))
atomic(OUT/'COMPLETE.json',dict(complete=True,evidence_sha256=sha(OUT/'evidence.json'),feature_records=288,orders=8,script_sha256=sha(Path(__file__))))
print('Exported288 feature records and8 actual stream compositions; no inference.')
