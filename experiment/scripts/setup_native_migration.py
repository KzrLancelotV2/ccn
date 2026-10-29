from pathlib import Path
import json,zipfile,hashlib
R=Path(__file__).resolve().parents[1];M=R/'reference/native_migration';M.mkdir(exist_ok=True)
with zipfile.ZipFile(R/'reference/native_migration.zip') as z:
 for member in z.namelist():
  assert (M/member).resolve().is_relative_to(M.resolve())
  p=M/member;data=z.read(member)
  if p.exists():assert p.read_bytes()==data,member
  else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
def link(dst,src):
 dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.exists():assert dst.resolve()==src.resolve()
 else:dst.symlink_to(src)
for name,folder in [('cifar10','cifar10/cifar-10-batches-py'),('cifar100','cifar100/cifar-100-python'),('cifar10c','cifar10c/CIFAR-10-C'),('cifar100c','cifar100c/CIFAR-100-C')]:
 manifest=R/'manifests'/('asset_'+name+'.json');a=json.loads(manifest.read_text());assert a['status']=='ready' and a['checksum_verified']
 link(M/'work/data'/folder.split('/')[-1],R/'data'/folder)
 (M/'work/data'/(name+'.extracted.json')).write_text(manifest.read_text())
for name in ['cifar10_resnet20','cifar10_resnet56','cifar100_resnet20']:
 manifest=R/'manifests'/('asset_'+name+'.json');a=json.loads(manifest.read_text());assert a['status']=='ready'
 src=R/'checkpoints'/a['filename'];assert hashlib.sha256(src.read_bytes()).hexdigest()==a['sha256']
 link(M/'work/downloads'/(name+'.pt'),src)
 (M/'work/downloads'/(name+'.pt.verified.json')).write_text(manifest.read_text())
cfg=json.loads((M/'outputs/research/gradient_baselines_v2_config.json').read_text())
for field in ['implementation_sha256','validation_sha256','calibration_sha256']:
 for rel,h in cfg[field].items():assert hashlib.sha256((M/rel).read_bytes()).hexdigest()==h,rel
print('MIGRATION_SETUP_VERIFIED',flush=True)
