"""Report bounded diagnostics without selecting a new main method."""
import argparse,collections,csv
from .common import *

def build(require_complete=False):
 fp=identity();records=[];completed=[]
 for j in jobs():
  if not (directory(j)/'summary.json').exists():continue
  m=verify(j,fp,True);completed.append(j)
  for n,metrics0 in m['metrics'].items():records.append(dict(**j,variant=n,**metrics0,stream_sha256=m['stream_sha256']))
 if require_complete:assert len(completed)==328
 panels=[];groups=collections.defaultdict(list)
 for r in records:groups[(r['phase'],r['dataset'],r['regime'],'clean' if r.get('corruption')=='clean' else 'corrupted',r['variant'])].append(r)
 for (phase,ds,reg,domain,v),rs in sorted(groups.items()):panels.append(dict(phase=phase,dataset=ds,regime=reg,domain=domain,variant=v,conditions=len(rs),accuracy=float(np.mean([r['accuracy'] for r in rs])),balanced_accuracy=float(np.mean([r['balanced_accuracy'] for r in rs])),per_order_seed={str(s):float(np.mean([r['accuracy'] for r in rs if r['seed']==s])) for s in sorted({r['seed'] for r in rs})}))
 pairs=[];by_condition=collections.defaultdict(dict)
 for r in records:by_condition[key({k:r[k] for k in r if k not in ['variant','accuracy','balanced_accuracy','stream_sha256']})][r['variant']]=r
 for ds in CFG['datasets']:
  for reg in CFG['regimes']:
   for v in CFG['decomposition']['variants']:
    vals=collections.defaultdict(list)
    for a in by_condition.values():
     if v not in a:continue
     r=a[v]
     if r['dataset']==ds and r['regime']==reg and r['corruption']!='clean':vals[r['corruption']].append(r['accuracy']-a['reference_ccn']['accuracy'])
    if len(vals)==15 and all(len(x)==3 for x in vals.values()):
     means=np.asarray([np.mean(vals[c]) for c in sorted(vals)]);rng=np.random.default_rng(20261027);dist=means[rng.integers(0,15,(10000,15))].mean(1)*100;pairs.append(dict(dataset=ds,regime=reg,variant=v,delta_vs_full_ccn_pp=float(means.mean()*100),ci95_pp=np.quantile(dist,[.025,.975]).tolist(),unit='corruption family',families=15))
 budget=[]
 for ds in CFG['datasets']:
  for reg in CFG['regimes']:
   for n in CFG['moment_budget']['samples_per_class']:
    seed_means={}
    for s in CFG['moment_budget']['subset_seeds']:
     rs=[r for r in records if r['phase']=='moment_budget' and r['dataset']==ds and r['regime']==reg and r['variant']==f'n{n}_s{s}']
     if len(rs)==4:seed_means[str(s)]=float(np.mean([r['accuracy'] for r in rs]))
    if len(seed_means)==3:budget.append(dict(dataset=ds,regime=reg,moment_examples_per_class=n,accuracy=float(np.mean(list(seed_means.values()))),per_subset_seed=seed_means,seed_mean_range=[min(seed_means.values()),max(seed_means.values())]))
 mixed=[]
 for r in records:
  if r['phase']!='mixed' or r['variant'].startswith('homogeneous_'):continue
  fields={k:r[k] for k in ['phase','dataset','regime','seed','group']};a=by_condition[key(fields)];reset=a['homogeneous_'+r['variant']]
  mixed.append(dict(**fields,method=r['variant'],accuracy=r['accuracy'],homogeneous_context_accuracy=reset['accuracy'],context_gap_pp=100*(r['accuracy']-reset['accuracy'])))
 mixed_summary=[]
 for ds in CFG['datasets']:
  for reg in CFG['regimes']:
   for method in sorted({r['method'] for r in mixed}):
    rs=[r for r in mixed if r['dataset']==ds and r['regime']==reg and r['method']==method]
    if rs:mixed_summary.append(dict(dataset=ds,regime=reg,method=method,seeds=len(rs),accuracy=float(np.mean([r['accuracy'] for r in rs])),homogeneous_context_accuracy=float(np.mean([r['homogeneous_context_accuracy'] for r in rs])),context_gap_pp=float(np.mean([r['context_gap_pp'] for r in rs]))))
 source={ds:source_record(ds) for ds in CFG['datasets'] if (OUT/'source'/ds/'COMPLETE.json').exists()}
 result=dict(complete=len(completed)==328 and len(source)==2,full_raw_audit=True,fingerprint=fp,protocol=CFG,completed=len(completed),expected=328,panels=panels,decomposition_intervals=pairs,moment_budget=budget,mixed_summary=mixed_summary,mixed_rows=mixed,source_preparation=source,generated_utc=now())
 atomic(OUT/'aggregate.json',result)
 if records:
  fields=sorted({k for r in records for k in r})
  with (OUT/'per_condition.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
 lines=['# Bounded CCN paper-completion study','',f'Audited jobs: {len(completed)}/328; moment preparations: {len(source)}/2. No new method is selected from these diagnostics.','', '## Normalization-moment components','','All15 severity-five corruptions, three ordering seeds, two orders, both CIFAR datasets. Clean is separate. The mean-only control retains scale estimation inside the corrected-mean formula. Full CCN/prior/Hybrid/source controls are reused.','', '| Dataset | Order | Domain | Variant | Accuracy % | Balanced % | Conditions |','|---|---|---|---|---:|---:|---:|']
 for r in panels:
  if r['phase']=='decomposition':lines.append(f"| {r['dataset']} | {r['regime']} | {r['domain']} | {r['variant']} | {100*r['accuracy']:.2f} | {100*r['balanced_accuracy']:.2f} | {r['conditions']} |")
 lines+=['','## Moment-pool sensitivity','','Four fixed corruption families/severity5/orderseed101. Temperature and preliminary priors are unchanged. This changes the moment-estimation subset only; it does not reduce all source-information requirements. Three subset seeds are not independently trained models.','', '| Dataset | Order | Examples/class | Mean accuracy % | Range of subset-seed means % |','|---|---|---:|---:|---:|']
 for r in budget:lines.append(f"| {r['dataset']} | {r['regime']} | {r['moment_examples_per_class']} | {100*r['accuracy']:.2f} | {100*r['seed_mean_range'][0]:.2f}–{100*r['seed_mean_range'][1]:.2f} |")
 for r in panels:
  if r['phase']=='moment_budget' and r['variant']=='reference_ccn':lines.append(f"| {r['dataset']} | {r['regime']} | 200 (saved reference) | {100*r['accuracy']:.2f} | fixed original pool |")
 lines+=['','## Within-batch mixed corruptions','','Each batch contains equal numbers of Gaussian noise, defocus blur, fog and JPEG severity5. Same9000 held-out identities/order as homogeneous controls. No reset at corruption changes; no domain indicators enter an adapter. Homogeneous controls select the same image/corruption/position from saved separate-domain trajectories. Differences measure context effects, not an oracle bound.','', '| Dataset | Order | Method | Mixed accuracy % | Homogeneous-context % | Difference pp | Seeds |','|---|---|---|---:|---:|---:|---:|']
 for r in mixed_summary:lines.append(f"| {r['dataset']} | {r['regime']} | {r['method']} | {100*r['accuracy']:.2f} | {100*r['homogeneous_context_accuracy']:.2f} | {r['context_gap_pp']:+.2f} | {r['seeds']} |")
 lines+=['','NOTE retains its separately IABN-trained source model; other methods retain their original source checkpoints. Shared architecture/streams do not imply equal source training. Historical reference devices and numerical environments are preserved. The within-batch mixed panel uses four corruption families at severity5, not all corruptions or arbitrary deployment shifts.','', 'All native predictions and matched controls are retained in the per-condition CSV/raw NPZ files, including losses. Bootstrap intervals use15corruption families only for the full decomposition panel. The smaller budget/mixed panels are descriptive; no image-IID significance claims are made. Source-preparation times describe the joint moment-subset pass, not comparable isolated preparation costs for every method.','']
 (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(dict(complete=result['complete'],completed=len(completed))),flush=True);return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');build(p.parse_args().require_complete)
