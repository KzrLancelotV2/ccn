"""Prediction/hash audit and separate full-system / attribution report."""
import sys,json,hashlib,argparse
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];OUT=R/'results/ccn_final_output_v1';M=R/'reference/ccn_final_output_v1'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--require-complete',action='store_true');args=ap.parse_args()
 matrix=json.loads((R/'manifests/ccn_final_output_matrix.json').read_text());rows=[];missing=[]
 for phase in ['primary','ablations']:
  for j in matrix:
   k='__'.join(str(j[n]) for n in ['dataset','architecture','corruption','severity','regime','seed']);p=OUT/phase/k/'summary.json'
   if not p.exists():missing.append(dict(phase=phase,job=j));continue
   r=json.loads(p.read_text());assert r['job']==j and r['complete'];assert digest(r['raw_path'])==r['raw_sha256']
   with np.load(r['raw_path']) as a:
    assert digest_array(a['indices'])==r['stream_sha256'];assert digest_array(a['labels'])==r['labels_sha256']
    for name,m in r['metrics'].items():assert abs(float((a[name]==a['labels']).mean())-m['accuracy'])<1e-12
   if phase=='ablations':
    mainrow=json.loads((OUT/'primary'/k/'summary.json').read_text());assert r['stream_sha256']==mainrow['stream_sha256'] and r['labels_sha256']==mainrow['labels_sha256']
   rows.append(dict(phase=phase,**r))
 if args.require_complete:assert not missing,len(missing)
 groups=[]
 for ds in ['cifar10','cifar100']:
  for regime in ['shuffled','moderate','class_sorted']:
   for domain in ['corruptions','clean']:
    selected=[r for r in rows if r['job']['dataset']==ds and r['job']['regime']==regime and ((r['job']['corruption']=='clean')==(domain=='clean'))];methods={}
    for r in selected:
     for n,m in r['metrics'].items():methods.setdefault(n,[]).append(m['accuracy']*100)
    groups.append(dict(dataset=ds,regime=regime,domain=domain,methods={n:dict(accuracy=float(np.mean(v)),conditions=len(v)) for n,v in methods.items()}))
 result=dict(groups=groups,missing=missing,audited_rows=len(rows),expected_rows=2736,working_version='final_output_calibration_v1',novelty='Class-mixture-referenced normalization correction only; EM, temperature calibration and Balanced BN are established ingredients.')
 (OUT/'aggregate.json').write_text(json.dumps(result,indent=2))
 lines=['# Adopted CCN server study','',result['novelty'],'',f"Audited {len(rows)}/2736 primary and ablation condition files. Historical local pilot completions reused. New main system finishes before ablation GPU work.",'',
  '## Full pipeline and ablations','', '| Dataset | Order | Domain | Readout | Accuracy | Conditions |','|---|---|---|---|---:|---:|']
 for g in groups:
  for name,v in g['methods'].items():lines.append(f"| {g['dataset']} | {g['regime']} | {g['domain']} | {name} | {v['accuracy']:.3f}% | {v['conditions']} |")
 lines+=['','## Attribution requirements','','Compare no_output_em (CCN native) against hybrid_normalization_native using the SAME actual warmup-derived internal prior. Compare ccn_shared_output against hybrid_normalization_shared_output: both use that same pre-normalization prior as their fixed output adjustment, with final temperature1. Source-normalization native/shared-output controls quantify what the estimated prior can accomplish without CCN or Hybrid normalization. These controls isolate the normalization rule; full refined-output accuracy alone does not demonstrate novelty.','',
 'Report shared-prior differences separately from the full calibrated-output-EM pipeline. EM and temperature calibration are not claimed as CCN innovations. No per-order winner selection. Source-fitted temperatures are frozen; one-component removals hold other parameters fixed. The full pipeline was selected after local pilot results were inspected. No broad superiority claim follows from partial coverage. These wall times are not isolated latency measurements.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('CCN_ADOPTED_REPORT',len(rows),'rows;',len(missing),'missing')
def digest_array(a):return hashlib.sha256(a.astype(np.int64).tobytes()).hexdigest()
if __name__=='__main__':main()
