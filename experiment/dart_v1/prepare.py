from .common import *

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    if (OUT/'FROZEN.json').exists():return identity()
    dep=ROOT/'results/unitta_v1/FROZEN.json';assert sha(dep)==CFG['dependency_fingerprint']
    provenance=json.loads(dep.read_text())
    for rel,h in provenance['files'].items():assert sha(ROOT/rel)==h,rel
    index=ROOT/'results/recent_baselines_v1/reference_index.json'
    (OUT/'reference_index.json').write_bytes(index.read_bytes());atomic(OUT/'matrix.json',jobs())
    paths=[dep,*PKG.glob('*.py'),PKG/'protocol.json',PKG/'README.md',OUT/'matrix.json',OUT/'reference_index.json']
    files=dict(provenance['files']);files.update({str(p.relative_to(ROOT)):sha(p) for p in paths})
    atomic(OUT/'FROZEN.json',dict(protocol=CFG,files=files,created_utc=now(),before_target_evaluation=True,dependency_fingerprint=sha(dep)))
    return identity()

if __name__=='__main__':print(prepare(),flush=True)
