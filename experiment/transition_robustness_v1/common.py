import hashlib,json,os
from pathlib import Path
from datetime import datetime,timezone
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PKG=Path(__file__).resolve().parent
OUT=ROOT/'results/transition_robustness_v1'
ARCHIVE=ROOT/'reference/ccn_final_output_v1'
CFG=json.loads((PKG/'protocol.json').read_text())
STATELESS=['source','batch_bn','ttn','hybrid_ttn']
BUNDLE=['ccn','matched_hybrid','balanced_bn']
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def ahash(x):return hashlib.sha256(np.asarray(x,dtype=np.int64).tobytes()).hexdigest()
def atomic(p,r):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(r,indent=2));t.replace(p)
def save(p,**a):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp.npz');np.savez_compressed(t,**a);t.replace(p)
def hold():
    if (OUT/'USER_HOLD.json').exists():raise RuntimeError('Transition study user hold active')
def segments(direction):return ['clean']+(CFG['corruptions'] if direction=='forward' else CFG['corruptions'][::-1])+['clean']
def key(j):return '__'.join(str(j[k]) for k in ['dataset','regime','seed','direction','group'])
def control_key(ds,c,r,s):return f'{ds}__{c}__{r}__{s}'
def jobs():
    return [dict(dataset=d,regime=r,seed=s,direction=v,group=g) for g in CFG['groups'] for d in CFG['datasets'] for r in CFG['regimes'] for s in CFG['seeds'] for v in CFG['directions']]
def fingerprint():
    p=OUT/'FROZEN.json';f=json.loads(p.read_text())
    for rel,h in f['files'].items():assert sha(ROOT/rel)==h,rel
    return sha(p)
def control(ds,c,r,s):
    p=OUT/'controls'/control_key(ds,c,r,s)/'summary.json';m=json.loads(p.read_text());raw=p.parent/'predictions.npz';assert sha(raw)==m['raw_sha256']
    with np.load(raw,allow_pickle=False) as z:a={n:z[n].copy() for n in z.files}
    assert ahash(a['indices'])==m['indices_sha256'] and ahash(a['labels'])==m['labels_sha256']
    for n,v in m['accuracy'].items():assert abs(float(np.mean(a[n]==a['labels']))-v)<1e-12
    return a,m
def verify(j,identity):
    p=OUT/'conditions'/key(j)/'summary.json';m=json.loads(p.read_text());assert m['complete'] and m['job']==j and m['fingerprint']==identity
    raw=p.parent/'predictions.npz';assert sha(raw)==m['raw_sha256']
    names=BUNDLE if j['group']=='ccn_bundle' else [j['group']]
    with np.load(raw,allow_pickle=False) as z:
        assert z['labels'].shape==(6,9000) and z['indices'].shape==(6,9000)
        for si,c in enumerate(segments(j['direction'])):
            a,_=control(j['dataset'],c,j['regime'],j['seed'])
            np.testing.assert_array_equal(z['indices'][si],a['indices']);np.testing.assert_array_equal(z['labels'][si],a['labels'])
            for n in names:
                assert z[n].shape==(6,9000)
                assert abs(float(np.mean(z[n][si]==z['labels'][si]))-m['segments'][si]['accuracy'][n])<1e-12
                if si==0:np.testing.assert_array_equal(z[n][si],a[n])
        if j['group']=='ccn_bundle':
            assert z['internal_priors'].shape[0:2]==(6,141)
            assert np.isfinite(z['internal_priors']).all()
    assert all(m['boundaries'][i]['before']==m['boundaries'][i-1]['after'] for i in range(1,6))
    return m
