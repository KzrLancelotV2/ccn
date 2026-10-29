"""Only complete method means are headline results; missing cells stay visible."""
import argparse,json,collections,sys,hashlib
from pathlib import Path
import numpy as np
from execution_scope import excluded_methods,method_enabled
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.vision_study import key,fingerprint,reused_results
p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');p.add_argument('--datasets',nargs='+');p.add_argument('--execution-scope',action='store_true');args=p.parse_args()
cfg=json.loads((R/'configs/vision_v1.json').read_text());matrix=json.loads((R/'manifests/vision_matrix.json').read_text())
prefix=''
if args.datasets:
 if not set(args.datasets).issubset({d['dataset'] for d in cfg['datasets']}):raise ValueError('Invalid report scope')
 cfg['datasets']=[d for d in cfg['datasets'] if d['dataset'] in args.datasets]
 matrix=[j for j in matrix if j['dataset'] in args.datasets]
 prefix='CIFAR_' if set(args.datasets)=={'cifar10','cifar100'} else 'SCOPED_'
excluded=excluded_methods() if args.execution_scope else set()
if excluded:
 matrix=[j for j in matrix if j['method'] not in excluded]
 cfg['methods']=[m for m in cfg['methods'] if m not in excluded]
 prefix+='BASELINES_'
root=R/'results/vision_v1';root.mkdir(exist_ok=True,parents=True)
rows=[];missing=[];streams={};identity=fingerprint();reuse=reused_results()
for job in matrix:
 path=root/key(job)/'summary.json'
 if path.exists():
  row=json.loads(path.read_text())
  if not row.get('complete_condition') or row['job']!=job or row['fingerprint']!=identity:raise ValueError('Invalid provenance: '+str(path))
 elif key(job) in reuse:
  row=reuse[key(job)]
  if not row['complete_condition']:missing.append(job)
 else:missing.append(job);continue
 stream=tuple(v for k,v in sorted(job.items()) if k!='method')
 if stream in streams and streams[stream]!=row['stream_sha256']:raise ValueError('Unmatched stream')
 streams[stream]=row['stream_sha256']
 if args.require_complete and not row.get('reused'):
  pred=path.parent/'predictions.npz'
  if hashlib.sha256(pred.read_bytes()).hexdigest()!=row['predictions_sha256']:raise ValueError('Prediction checksum mismatch')
  data=np.load(pred,allow_pickle=False)
  for name,metric in row['metrics'].items():
   expected=row['new_native_metrics']['accuracy'] if name=='native' and row.get('native_readout_reused') else metric['accuracy']
   if abs(float((data[name]==data['labels']).mean())-expected)>1e-12:raise ValueError('Metric replay mismatch')
 rows.append(row)
groups=collections.defaultdict(list)
for row in rows:
 j=row['job'];groups[(j['dataset'],j['regime'],j['method'],j['corruption']=='clean')].append(row)
lines=['# Vision v1 results','',f'Completed conditions: {len(matrix)-len(missing)}/{len(matrix)}. Missing: {len(missing)}. Reused records: {sum(r.get("reused",False) for r in rows)}.',
 '','Partial sets are not reported as complete means. Clean and corrupted results are separate. Accuracy is a percentage; stream seeds are not independently trained models.','']
tables=[]
if excluded:lines+=['Execution exclusions: '+', '.join(sorted(excluded))+'. These methods were unscheduled by the user; previous results are preserved separately. Completion below refers only to the remaining baseline scope.','']
for d in cfg['datasets']:
 dataset=d['dataset'];lines+=['## '+dataset+' / '+d['architecture'],'']
 for regime in cfg['regimes']:
  lines+=['### '+regime,'','| Method | Corrupted cells | Native accuracy | Output EM accuracy | Native balanced accuracy | Clean native |','|---|---:|---:|---:|---:|---:|']
  for method in cfg['methods']:
   corrupt=groups[(dataset,regime,method,False)];clean=groups[(dataset,regime,method,True)]
   mean=lambda rs,readout,metric:100*float(np.mean([r['metrics'][readout][metric] for r in rs]))
   n=len(cfg['corruptions'])*len(cfg['severities'])*len(cfg['seeds']);record=dict(dataset=dataset,regime=regime,method=method,cells=len(corrupt),expected=n)
   if len(corrupt)==n:
    record.update(native=mean(corrupt,'native','accuracy'),em=mean(corrupt,'output_em','accuracy') if all('output_em' in r['metrics'] for r in corrupt) else None,balanced=mean(corrupt,'native','balanced_accuracy'))
    fields=[f"{record[k]:.3f}" if record[k] is not None else 'pending' for k in ('native','em','balanced')]
   else:fields=['pending']*3
   cleanvalue=f"{mean(clean,'native','accuracy'):.3f}" if len(clean)==len(cfg['seeds']) else 'pending'
   lines.append(f'| {method} | {len(corrupt)}/{n} | '+' | '.join(fields+[cleanvalue])+' |');tables.append(record)
  lines+=['']
  ccn=groups[(dataset,regime,'ccn',False)]
  if len(ccn)==225:
   lines+=['Paired CCN minus baseline accuracy differences (percentage points); 95% corruption-cluster bootstrap intervals:','']
   for method in cfg['methods']:
    baseline=groups[(dataset,regime,method,False)]
    if method=='ccn' or len(baseline)!=225:continue
    for readout in ('native','output_em'):
     if not all(readout in r['metrics'] for r in baseline):continue
     averages=lambda rs:[np.mean([r['metrics'][readout]['accuracy'] for r in rs if r['job']['corruption']==c]) for c in cfg['corruptions']]
     diff=100*(np.asarray(averages(ccn))-np.asarray(averages(baseline)))
     rng=np.random.default_rng(1701);boot=diff[rng.integers(0,15,size=(10000,15))].mean(1);lo,hi=np.percentile(boot,[2.5,97.5])
     lines.append(f'- {method}, {readout}: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}].')
  attr=groups[(dataset,regime,'attribution',False)]
  if len(attr)==225:
   for a,b in [('ccn_em_none','hybrid_em_none'),('ccn_em_fixed','hybrid_em_fixed')]:
    delta=100*np.mean([r['metrics'][a]['accuracy']-r['metrics'][b]['accuracy'] for r in attr]);lines+=['',f'Attribution {a} minus {b}: {delta:+.3f} pp.']
  elif 'attribution' not in excluded:lines+=['',f'Attribution: {len(attr)}/225 cells; pending.']
lines+=['','Completed matching historical runs are reused from audited original prediction archives, retained on the PC. These are not A100 reruns. The original class-sorted RNG/order is preserved. BatchBN native is reused while its previously unavailable output-EM readout is added. Pending local native-v2 gradient streams are reserved for the existing local queue, preventing duplicate server work.','', 'TTN is an independent paper reproduction with documented implementation choices. Source calibration/post-training budgets differ and are disclosed in configs/vision_v1.json. Native CCN uses internal EM. Efficiency profiles are under diagnostics/profile_*; concurrent run times are not isolated latency results.']
if args.require_complete and missing:raise ValueError(f'{len(missing)} conditions remain')
(root/(prefix+'REPORT.md')).write_text('\n'.join(lines)+'\n')
(root/(prefix+'aggregate.json')).write_text(json.dumps(dict(complete=not missing,completed=len(matrix)-len(missing),expected=len(matrix),datasets=[d['dataset'] for d in cfg['datasets']],excluded_methods=sorted(excluded),tables=tables),indent=2))
(root/(prefix+'missing.json')).write_text(json.dumps(missing))
print('REPORT',len(rows),'/',len(matrix),flush=True)
