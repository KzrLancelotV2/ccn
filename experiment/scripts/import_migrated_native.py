"""Audit newly finished migrated streams and atomically import main CIFAR metrics."""
import json,gzip,hashlib,fcntl
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];M=R/'reference/native_migration';D=M/'outputs/research/results/gradient_baselines_native_v2'
lock=(R/'manifests/reuse_import.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
p=R/'manifests/legacy_results.json.gz'
with gzip.open(p,'rt') as f:payload=json.load(f)
key=lambda j:'__'.join(str(j[k]) for k in ('dataset','architecture','method','corruption','severity','regime','seed'))
seen={key(r['job']) for r in payload['rows']};added=0
cfg=json.loads((M/'outputs/research/gradient_baselines_v2_config.json').read_text());ch=hashlib.sha256(json.dumps(cfg,sort_keys=True,indent=2).encode()).hexdigest()
for meta in sorted(D.glob('cifar100_resnet20_*.json')):
 row=json.loads(meta.read_text());assert row['config_sha256']==ch
 jobs=[]
 for method,legacy in [('tent','tent_adam'),('eata','eata'),('tribe','tribe')]:
  j=dict(dataset=row['dataset'],architecture=row['architecture'],method=method,corruption=row['corruption'],severity=1 if row['corruption']=='clean' else row['severity'],regime='shuffled' if row['regime']=='iid' else row['regime'],seed=row['seed'])
  if key(j) not in seen:jobs.append((j,legacy))
 if not jobs:continue
 raw=meta.with_suffix('.npz');assert raw.exists() and hashlib.sha256(raw.read_bytes()).hexdigest()==row['raw_sha256']
 with np.load(raw,allow_pickle=False) as z:
  ids=z['indices'];labels=z['labels'];names=z['method_names'].tolist();counts=np.bincount(labels)
  assert len(ids)==9000 and len(np.unique(ids))==9000
  original_metrics={m['method']:m for m in row['metrics']}
  for job,legacy in jobs:
   metrics={};hashes={}
   for readout,suffix in [('native',''),('output_em','_em')]:
    a=z['predictions'][names.index(legacy+suffix)];acc=float((a==labels).mean())
    assert abs(acc-original_metrics[legacy+suffix]['accuracy'])<1e-12
    metrics[readout]=dict(accuracy=acc,balanced_accuracy=float(np.mean(np.bincount(labels,weights=(a==labels),minlength=len(counts))/counts)))
    hashes[readout]=hashlib.sha256(a.astype(np.int64).tobytes()).hexdigest()
   payload['rows'].append(dict(job=job,samples=len(ids),stream_sha256=hashlib.sha256(ids.astype(np.int64).tobytes()).hexdigest(),class_counts=counts.tolist(),complete_condition=True,metrics=metrics,reused=True,provenance=dict(suite='gradient_baselines_native_v2',execution_host='westlake-4gpu',metadata=str(meta),raw=str(raw),raw_sha256=row['raw_sha256'],config_sha256=ch,metadata_sha256=hashlib.sha256(meta.read_bytes()).hexdigest(),prediction_sha256=hashes,verification='Migrated unchanged native algorithms; raw SHA256 and prediction accuracy replay verified on A100 outputs.')))
   seen.add(key(job));added+=1
if added or payload.get('migration_owner')!='reference/native_migration: A100; local queue stopped':
 payload['migration_owner']='reference/native_migration: A100; local queue stopped'
 for reservation in payload.get('reserved_local',[]):reservation['owner']='migrated native A100 runner; local GPU stopped'
 payload['counts']={}
 for row in payload['rows']:
  label=row['provenance']['suite']+':'+row['job']['method']
  payload['counts'][label]=payload['counts'].get(label,0)+1
 tmp=p.with_name('legacy_results.migration.pending.gz')
 with gzip.open(tmp,'wt') as f:json.dump(payload,f,separators=(',',':'))
 tmp.replace(p)
print('MIGRATION_IMPORT',added,flush=True)
