"""Pin existing stream/checkpoint provenance plus new official code and interface."""
import subprocess
from .common import *

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    if (OUT/'FROZEN.json').exists():return identity()
    dep=ROOT/'results/recent_baselines_v1/FROZEN.json'
    assert sha(dep)==CFG['dependency_fingerprint']
    provenance=json.loads(dep.read_text())
    for rel,h in provenance['files'].items():assert sha(ROOT/rel)==h,rel
    repo=ROOT/'third_party/UniTTA'
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==CFG['author_commit']
    assert not subprocess.check_output(['git','-C',str(repo),'diff','--name-only'],text=True).strip()
    index=ROOT/'results/recent_baselines_v1/reference_index.json'
    (OUT/'reference_index.json').write_bytes(index.read_bytes())
    atomic(OUT/'matrix.json',jobs())
    paths=[dep,*PKG.glob('*.py'),PKG/'protocol.json',PKG/'README.md',OUT/'matrix.json',OUT/'reference_index.json']
    paths+=list((repo/'core').rglob('*.py'))+list((repo/'configs').rglob('*.yaml'))+[repo/'TTA.py',repo/'README.md',repo/'sh/run.sh']
    paths+=list((ROOT/'recent_baselines_v1').glob('*.py'))
    files=dict(provenance['files']);files.update({str(p.relative_to(ROOT)):sha(p) for p in paths})
    atomic(OUT/'FROZEN.json',dict(protocol=CFG,files=files,created_utc=now(),before_target_evaluation=True,
        dependency_fingerprint=sha(dep),controls_provenance='Inherited immutable raw-audited CCN/NOTE controls and exact stream identities; no legacy accuracy reruns.'))
    return identity()

if __name__=='__main__':print(prepare(),flush=True)
