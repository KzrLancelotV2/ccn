"""Audit raw predictions; compare only identical completed condition/stream cells."""
import argparse,csv
from .common import *
from .runner import references
NAMES={'source':'Source','batch_bn':'Batch BN','ttn':'TTN','hybrid_ttn':'Hybrid','balanced_bn':'Balanced BN','unmix_tns':'UnMix-TNS','tent':'TENT','eata':'EATA','tribe':'TRIBE','ccn_current_native':'CCN','note_common_checkpoint':'NOTE (shared checkpoint)'}

def build(require_complete=False):
 fp=identity();refs=references();records=[];complete=[]
 for j in jobs():
  p=OUT/'conditions'/key(j)/'summary.json'
  if not p.exists():continue
  r=verify(j,fp);assert all(x['stream_sha256']==r['stream_sha256'] for x in refs[key(j)])
  complete.append(r)
  records.append(dict(**j,method='note_common_checkpoint',**r['metrics'],stream_sha256=r['stream_sha256']))
  for b in refs[key(j)]:records.append(dict(**j,method=b['method'],accuracy=float(b['accuracy']),balanced_accuracy=float(b['balanced_accuracy']),stream_sha256=b['stream_sha256']))
 if require_complete:assert len(complete)==684
 panels={}
 for name,pred in [('all_completed_corruptions',lambda r:r['corruption']!='clean'),('severity5_completed',lambda r:r['corruption']!='clean' and r['severity']==5),('clean',lambda r:r['corruption']=='clean')]:
  group={}
  for regime in CFG['regimes']:
   rr=[r for r in records if pred(r) and r['regime']==regime]
   if not rr:continue
   methods={}
   for method in sorted({r['method'] for r in rr}):
    rows=[r for r in rr if r['method']==method]
    per_seed={str(s):float(np.mean([v['accuracy'] for v in rows if v['seed']==s])) for s in CFG['seeds'] if any(v['seed']==s for v in rows)}
    methods[method]=dict(accuracy=float(np.mean([r['accuracy'] for r in rows])),balanced_accuracy=float(np.mean([r['balanced_accuracy'] for r in rows])),conditions=len(rows),per_order_seed_accuracy=per_seed)
   group[regime]=methods
  panels[name]=group
 result=dict(version=CFG['version'],complete=len(complete)==684,completed=len(complete),total=684,corrupted_completed=sum(x['job']['corruption']!='clean' for x in complete),qualification=CFG['qualification'],protocol=CFG,panels=panels,fingerprint=fp,generated_utc=now(),reference_csv_sha256=sha(REFERENCE/'cifar_native_per_condition.csv'))
 atomic(OUT/'aggregate.json',result)
 if records:
  with (OUT/'per_condition.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 lines=['# NOTE on CIFAR-10: common-checkpoint comparison','',f"Audited completion: {len(complete)}/684 conditions ({result['corrupted_completed']}/675 corrupted).",'',CFG['qualification'],'','Accuracy (%), higher is better. Each baseline is reused on exactly the completed NOTE conditions; partial panels are not full-benchmark estimates. Clean results are separate. Native predictions only, no output EM.','']
 for panel,regimes in panels.items():
  lines+=['## '+panel.replace('_',' '),'','| Method | Shuffled | Class-sorted | Moderate |','|---|---:|---:|---:|']
  names=sorted({m for a in regimes.values() for m in a})
  for m in names:
   cells=[f"{100*regimes[r][m]['accuracy']:.2f} (n={regimes[r][m]['conditions']})" if r in regimes and m in regimes[r] else '—' for r in ['shuffled','class_sorted','moderate']]
   lines.append('| '+NAMES.get(m,m)+' | '+' | '.join(cells)+' |')
  lines+=['']
 lines+=['## Interpretation limits','','The original NOTE recipe trains its source ResNet18 with IABN. This port inserts the authors’ IABN into the shared ordinary-BN ResNet20. It tests compatibility with our shared-checkpoint protocol; it does not reproduce the original source recipe. Poor performance cannot establish that fully trained NOTE is inferior.','All 15 corruptions, five severities, three ordering seeds and three stream regimes are frozen before evaluation. The same 9000 held-out identities are used in shuffled/sorted conditions; moderate imbalance uses the saved 5:1 construction. Seeds vary stream order and adaptation randomness, not source training.','Author IABN/PBRS/HLoss are imported unchanged. Source-only gates compare logits, predictions, PBRS memory, trainable state and optimizer state with the unchanged author NOTE class. Grouped inference only spans images before the next 64-sample update.','Author parameters are preserved, including effective weight decay 0.0005 caused by the upstream truthy override of a zero command-line value. No target tuning. Existing baseline outputs are hash checked and reused.','']
 (OUT/'REPORT.md').write_text('\n'.join(lines));print(json.dumps(dict(completed=len(complete),total=684,aggregate_sha256=sha(OUT/'aggregate.json'))),flush=True)
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');build(p.parse_args().require_complete)
