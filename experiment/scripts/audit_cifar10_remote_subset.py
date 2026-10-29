import hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from src.vision_study import fingerprint
rows=[]
for method in ['ttn','batch_bn']:
 for p in sorted(Path('results/vision_v1').glob(f'cifar10__resnet20__{method}__*__5__*__101/summary.json')):
  r=json.loads(p.read_text())
  if r['job']['regime'] not in ['shuffled','class_sorted']:continue
  assert r['complete_condition'] and r['fingerprint']==fingerprint()
  raw=p.parent/'predictions.npz'
  assert hashlib.sha256(raw.read_bytes()).hexdigest()==r['predictions_sha256']
  with np.load(raw) as a:
   assert hashlib.sha256(a['indices'].astype(np.int64).tobytes()).hexdigest()==r['stream_sha256']
   for k,m in r['metrics'].items():
    expected=r['new_native_metrics']['accuracy'] if k=='native' and r.get('native_readout_reused') else m['accuracy']
    assert abs(float((a[k]==a['labels']).mean())-expected)<1e-12
   r['labels_sha256']=hashlib.sha256(a['labels'].astype(np.int64).tobytes()).hexdigest()
  r['raw_audit']='SHA256, stream indices and prediction-derived accuracy verified'
  rows.append(r)
assert len(rows)==60,len(rows)
Path('manifests/current_ccn_cifar10_remote_audit.json').write_text(json.dumps(rows,indent=2))
print('Verified 60 saved TTN/BatchNorm conditions; no inference performed.')
