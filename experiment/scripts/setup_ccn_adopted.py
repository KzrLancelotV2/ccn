import json,hashlib,zipfile
from pathlib import Path
R=Path(__file__).resolve().parents[1];M=R/'reference/ccn_final_output_v1';M.mkdir(exist_ok=True)
archive=R/'reference/adopted_ccn_package.zip'
with zipfile.ZipFile(archive) as z:
 for name in z.namelist():
  p=M/name;assert p.resolve().is_relative_to(M.resolve());data=z.read(name)
  if p.exists():assert p.read_bytes()==data,name
  else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
manifest=json.loads((M/'package_manifest.json').read_text())
for rel,h in manifest['files'].items():assert hashlib.sha256((M/rel).read_bytes()).hexdigest()==h,rel
for name in ['data','downloads','third_party']:
 dst=M/'work'/name;src=R/'reference/native_migration/work'/name;assert src.is_dir();dst.parent.mkdir(exist_ok=True)
 if dst.exists():assert dst.resolve()==src.resolve()
 else:dst.symlink_to(src,target_is_directory=True)
for name in ['core.py','evaluate.py','extra_baselines.py','vendor/resnet.py']:
 original=R/'reference/native_migration/outputs/research'/name
 assert hashlib.sha256((M/'outputs/research'/name).read_bytes()).hexdigest()==hashlib.sha256(original.read_bytes()).hexdigest(),name
for rel in ['work/third_party/TRIBE/core/utils/balanced_bn_pyv.py','work/third_party/TRIBE/core/utils/bn_layers.py','work/third_party/unmixtns/tta_experiments/unmixtns.py']:
 original=R/'reference/native_migration'/rel
 assert (M/rel).resolve()==original.resolve()
(R/'results/ccn_final_output_v1').mkdir(exist_ok=True);(R/'logs/ccn_final_output_v1').mkdir(exist_ok=True)
print('ADOPTED_CCN_PACKAGE_VERIFIED',len(manifest['files']),manifest['local_pilot_conditions'])
