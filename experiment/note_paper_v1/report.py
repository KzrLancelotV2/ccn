"""Raw-audited native and extension tables. Preserve negative outcomes and scope."""
import argparse,collections,csv
from .common import *
from .evidence import *

def recovery(pred,y,reset):
 ws=[]
 for lo in range(0,len(y),640):
  hi=min(len(y),lo+640);a=float(np.mean(pred[lo:hi]==y[lo:hi]));b=float(np.mean(reset[lo:hi]==y[lo:hi]));ws.append(dict(start=lo,end=hi,accuracy=a,reset_accuracy=b,gap_pp=100*(a-b),full=hi-lo==640))
 for i in range(2,len(ws)):
  if all(w['full'] and w['gap_pp']>=-1 for w in ws[i-2:i+1]):return dict(recovered=True,samples=ws[i]['end'],windows=ws)
 return dict(recovered=False,samples=None,windows=ws)

def external_panels():
 """Only full-scope aggregate references; never compare these with partial NOTE rows."""
 out={}
 for n in ['cifar10_resnet20','cifar100_resnet20']:
  rs=[r for vv in references().values() for r in vv if r['dataset']==profile(n)['dataset']]
  for domain in ['clean','corrupted']:
   for regime in CFG['evaluation']['regimes']:
    group=[r for r in rs if r['regime']==regime and (r['corruption']=='clean')==(domain=='clean')]
    out[(n,domain,regime)]={method:{k:float(np.mean([float(r[k]) for r in group if r['method']==method])) for k in ['accuracy','balanced_accuracy']} for method in sorted({r['method'] for r in group})}
 tiny=json.loads((ROOT/'results/tiny_v1/CORRUPTION_aggregate.json').read_text());assert tiny['complete'] and tiny['full_raw_audit']
 for method,regimes in tiny['groups'].items():
  for regime,d in regimes.items():
   a=d['corrupted'];assert a['complete'] and a['completed']==225
   out.setdefault(('tiny_resnet18','corrupted',regime),{})[method]=a['metrics']['native']
 clean=json.loads((ROOT/'results/paper_followup_v1/aggregate.json').read_text());assert clean['complete'] and clean['full_raw_audit']
 for regime,d in clean['tiny_independent_clean_means'].items():out[('tiny_resnet18','clean',regime)]=d.copy()
 eata=json.loads((ROOT/'results/eata_fisher_fix_v1/aggregate.json').read_text());assert eata['complete'] and eata['full_raw_audit']
 for row in eata['groups']:
  if row['scope']=='tiny':out[('tiny_resnet18','corrupted' if row['domain']=='corruptions' else 'clean',row['regime'])]['eata']=row['means']['native']
 vgg=json.loads((ROOT/'results/vgg_backbone_v1/aggregate.json').read_text());assert vgg['complete'] and vgg['full_raw_audit']
 for regime,d in vgg['means'].items():out[('cifar10_vgg16_bn','corrupted',regime)]=d
 return out

def build(require_complete=False):
 fp=eval_identity();records=[];sequences=[];done=[];js=jobs()
 for j in js:
  if not (directory(j)/'summary.json').exists():continue
  m=verify(j,fp,check_stream=True,check_em=True);done.append(j)
  if j['phase']!='transition':
   for n in READOUTS:records.append(dict(**j,method=n,**m['metrics'][n],stream_sha256=m['stream_sha256']))
  else:
   with np.load(directory(j)/'predictions.npz',allow_pickle=False) as a:
    for i,c in enumerate(segments(j)):
     y=a[f'{i}_labels']
     for n in READOUTS:
      pred=a[f'{i}_{n}'];reset=a[f'{i}_reset_{n}'];acc=float(np.mean(pred==y));ra=float(np.mean(reset==y));tail=(len(y)-1)//64*64-9*64
      sequences.append(dict(**j,segment=i,corruption=c,method=n,accuracy=acc,reset_accuracy=ra,gap_pp=100*(acc-ra),early_accuracy=float(np.mean(pred[:640]==y[:640])),late_accuracy=float(np.mean(pred[tail:]==y[tail:])),recovery=recovery(pred,y,reset)))
 if require_complete:assert len(done)==len(js)==2188
 groups=collections.defaultdict(list)
 for r in records:groups[(r['profile'],r['phase'],'clean' if r['corruption']=='clean' else 'corrupted',r['regime'],r['method'])].append(r)
 panels=[];comparisons=[];external=external_panels()
 for (n,phase,domain,regime,method),rs in sorted(groups.items()):
  expected=sum(j['profile']==n and j['phase']==phase and j.get('regime')==regime and (j.get('corruption')=='clean')==(domain=='clean') for j in js)
  panel=dict(profile=n,phase=phase,domain=domain,regime=regime,method=method,conditions=len(rs),expected=expected,complete=len(rs)==expected,accuracy=float(np.mean([r['accuracy'] for r in rs])),balanced_accuracy=float(np.mean([r['balanced_accuracy'] for r in rs])),per_order_seed={str(s):float(np.mean([r['accuracy'] for r in rs if r['seed']==s])) for s in sorted({r['seed'] for r in rs})});panels.append(panel)
  if phase=='main' and method=='note' and panel['complete']:
   for b,bm in external.get((n,domain,regime),{}).items():comparisons.append(dict(profile=n,domain=domain,regime=regime,baseline=b,note_accuracy=panel['accuracy'],baseline_accuracy=bm['accuracy'],difference_pp=100*(panel['accuracy']-bm['accuracy']),note_balanced_accuracy=panel['balanced_accuracy'],baseline_balanced_accuracy=bm['balanced_accuracy']))
 # Paired family bootstrap for native NOTE minus its frozen source and matched CIFAR baselines.
 paired=[]
 for n in CFG['profiles']:
  for regime in CFG['evaluation']['regimes']:
   rows=[r for r in records if r['profile']==n and r['phase']=='main' and r['regime']==regime and r['corruption']!='clean' and r['method']=='note']
   expected=45 if n=='cifar10_vgg16_bn' else 225
   if len(rows)!=expected:continue
   contrast=collections.defaultdict(lambda:collections.defaultdict(list))
   own={key({k:r[k] for k in ['phase','profile','corruption','severity','regime','seed']}):r for r in records if r['method']=='iabn_source'}
   for r in rows:
    j={k:r[k] for k in ['phase','profile','corruption','severity','regime','seed']};contrast['iabn_source'][r['corruption']].append(r['accuracy']-own[key(j)]['accuracy'])
    for b in baseline(j):contrast[b['method']][r['corruption']].append(r['accuracy']-float(b['accuracy']))
   for b,families in contrast.items():
    vals=np.asarray([np.mean(families[c]) for c in sorted(families)]);assert len(vals)==15;rng=np.random.default_rng(CFG['reporting']['bootstrap_seed']);dist=vals[rng.integers(0,15,(10000,15))].mean(1)*100
    paired.append(dict(profile=n,regime=regime,baseline=b,difference_pp=float(vals.mean()*100),ci95_pp=np.quantile(dist,[.025,.975]).tolist(),bootstrap_unit='corruption family',families=15,resamples=10000))
 transition_summary=[]
 for n in CFG['transitions']['profiles']:
  for regime in CFG['transitions']['regimes']:
   for method in READOUTS:
    rr=[r for r in sequences if r['profile']==n and r['regime']==regime and r['method']==method];ret=[r for r in rr if r['segment']==5];cor=[r for r in rr if r['corruption']!='clean']
    if ret:transition_summary.append(dict(profile=n,regime=regime,method=method,sequences=len(ret),corruption_accuracy=float(np.mean([r['accuracy'] for r in cor])),return_clean_accuracy=float(np.mean([r['accuracy'] for r in ret])),return_clean_gap_pp=float(np.mean([r['gap_pp'] for r in ret])),not_recovered=sum(not r['recovery']['recovered'] for r in ret)))
 timings={p.stem:json.loads(p.read_text()) for p in (OUT/'timing').glob('*.json')}
 for t in timings.values():assert t['complete'] and t['fingerprint']==fp
 result=dict(study=CFG['study'],accuracy_complete=len(done)==2188,complete=len(done)==2188 and len(timings)==2,full_raw_audit=True,completed=len(done),expected=2188,fingerprint=fp,protocol=CFG,panels=panels,comparisons=comparisons,paired_native_intervals=paired,transition_summary=transition_summary,transition_rows=sequences,timing=timings,source_training={n:source_complete(n) for n in CFG['profiles'] if (source_dir(n)/'COMPLETE.json').exists()},generated_utc=now())
 atomic(OUT/'aggregate.json',result)
 if records:
  with (OUT/'per_condition.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 lines=['# NOTE matched-architecture campaign','',f'Audited accuracy jobs: {len(done)}/2188. Isolated timing datasets: {len(timings)}/2.','',CFG['source']['qualification'],'','Native NOTE is the comparator. Output EM is a separately labelled extension. Frozen IABN-source readout measures the online adaptation gain conditional on NOTE source training. Ordering seeds are not source-training replicates. No target tuning or checkpoint selection.','', '| Profile | Phase | Domain | Order | Readout | Accuracy % | Balanced % | Conditions |','|---|---|---|---|---|---:|---:|---:|']
 for r in panels:lines.append(f"| {r['profile']} | {r['phase']} | {r['domain']} | {r['regime']} | {r['method']} | {100*r['accuracy']:.2f} | {100*r['balanced_accuracy']:.2f} | {r['conditions']}/{r['expected']} |")
 lines+=['','## Completed matched-scope native comparisons','','| Profile | Domain | Order | Baseline | NOTE % | Baseline % | Difference pp |','|---|---|---|---|---:|---:|---:|']
 for r in comparisons:lines.append(f"| {r['profile']} | {r['domain']} | {r['regime']} | {r['baseline']} | {100*r['note_accuracy']:.2f} | {100*r['baseline_accuracy']:.2f} | {r['difference_pp']:+.2f} |")
 lines+=['','## Transition recovery','','| Profile | Order | Readout | Corrupted % | Return-clean % | Return gap pp | Not recovered / sequences |','|---|---|---|---:|---:|---:|---:|']
 for r in transition_summary:lines.append(f"| {r['profile']} | {r['regime']} | {r['method']} | {100*r['corruption_accuracy']:.2f} | {100*r['return_clean_accuracy']:.2f} | {r['return_clean_gap_pp']:+.2f} | {r['not_recovered']}/{r['sequences']} |")
 lines+=['','Recovery is three consecutive full 640-image windows within 1pp of (or better than) the fresh reset control. It is a descriptive threshold, not statistical equivalence. All 24 sequence directions/seeds are retained.','', '## Isolated timing','','| Profile | ms/image | images/s | Peak bytes |','|---|---:|---:|---:|']
 for n,t in timings.items():lines.append(f"| {n} | {t['median_milliseconds_per_image']:.4f} | {t['median_samples_per_second']:.1f} | {t['peak_memory_bytes']} |")
 lines+=['','Tiny and VGG use fixed transfers of NOTE settings, not original-paper reproductions. The main three datasets cover all five severities; VGG is severity-five only. Tiny clean results use the independent official validation cohort; corrupted and clean Tiny images are not paired. Corrected EATA results are reused, including its poor Tiny transfer. Full ImageNet, audio and MobileNet are excluded.','Only complete matching panels are compared with saved aggregate baselines. Earlier ordinary-BN-to-IABN insertion results and the official ResNet18 pilot remain separate. Intervals resample corruption families, not individual images; one fitted source model per profile limits training-seed conclusions.','']
 (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(dict(completed=len(done),expected=2188,complete=result['complete'])),flush=True);return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');build(p.parse_args().require_complete)
