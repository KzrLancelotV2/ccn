"""Audited complete-panel comparisons; partial scopes never replace paper means."""
import argparse
import collections
import csv
from .common import *


def report(require_complete=False):
    fp=identity();js=jobs();records=[];sequences=[];done=[]
    for j in js:
        if not (directory(j)/'summary.json').exists():continue
        m=verify(j,fp);done.append(j)
        if j['phase'] in ['main','correlation']:
            s=m['segments'][0];r=dict(**j,**s['metrics'],samples=s['samples'],stream_sha256=s['stream_sha256'],reused_pilot=bool(m.get('reused_pilot')))
            records.append(r)
        else:
            for i,s in enumerate(m['segments']):
                sequences.append(dict(**j,segment=i,segment_corruption=s['corruption'],accuracy=s['metrics']['accuracy'],
                                      balanced_accuracy=s['metrics']['balanced_accuracy'],reset_accuracy=s['reset_metrics']['accuracy'],
                                      continuous_minus_reset_pp=100*(s['metrics']['accuracy']-s['reset_metrics']['accuracy'])))
    if require_complete:assert len(done)==2200
    grouped=collections.defaultdict(list)
    for r in records:
        grouped[(r['method'],r['profile'],r['phase'],'clean' if r['corruption']=='clean' else 'corrupted',r['regime'])].append(r)
    from note_paper_v1.report import external_panels
    external=external_panels()
    recent=json.loads((ROOT/'results/recent_baselines_v1/aggregate.json').read_text())
    assert recent['complete'] and recent['fingerprint']==CFG['dependency_fingerprint']
    for r in recent['panels']:
        if r['phase']=='main' and r['complete']:
            external.setdefault((r['profile'],r['domain'],r['regime']),{})[r['method']]={k:r[k] for k in ['accuracy','balanced_accuracy']}
    note=json.loads((ROOT/'results/note_paper_v1/aggregate.json').read_text());assert note['complete']
    for r in note['panels']:
        if r['phase']=='main' and r['method']=='note' and r['complete']:
            external.setdefault((r['profile'],r['domain'],r['regime']),{})['note']={k:r[k] for k in ['accuracy','balanced_accuracy']}
    panels=[];comparisons=[];intervals=[]
    for (method,name,phase,domain,regime),rs in sorted(grouped.items()):
        expected=sum(j['method']==method and j['profile']==name and j['phase']==phase and j.get('regime')==regime and (j.get('corruption')=='clean')==(domain=='clean') for j in js)
        panel=dict(method=method,profile=name,phase=phase,domain=domain,regime=regime,completed=len(rs),expected=expected,complete=len(rs)==expected,
                   accuracy=float(np.mean([r['accuracy'] for r in rs])),balanced_accuracy=float(np.mean([r['balanced_accuracy'] for r in rs])),
                   by_order_seed={str(s):float(np.mean([r['accuracy'] for r in rs if r['seed']==s])) for s in sorted({r['seed'] for r in rs})})
        panels.append(panel)
        if phase=='main' and panel['complete']:
            for b,v in external.get((name,domain,regime),{}).items():
                comparisons.append(dict(method=method,profile=name,domain=domain,regime=regime,baseline=b,
                                        method_accuracy=panel['accuracy'],baseline_accuracy=v['accuracy'],difference_pp=100*(panel['accuracy']-v['accuracy'])))
        if phase=='main' and domain=='corrupted' and panel['complete']:
            families=collections.defaultdict(list)
            for r in rs:
                j={k:r[k] for k in ['method','profile','phase','corruption','severity','regime','seed']}
                cr=controls()[stream_key(j)];families[r['corruption']].append(r['accuracy']-cr['ccn_accuracy'])
            vals=np.array([np.mean(families[c]) for c in sorted(families)]);assert len(vals)==15
            rng=np.random.default_rng(20261029);boot=vals[rng.integers(0,15,(10000,15))].mean(1)*100
            intervals.append(dict(method=method,profile=name,regime=regime,contrast='method minus native CCN',difference_pp=float(vals.mean()*100),ci95_pp=np.quantile(boot,[.025,.975]).tolist(),unit='15 corruption families; ordering seeds and severities averaged first',families_won=int((vals>0).sum())))
    timing={p.stem:json.loads(p.read_text()) for p in (OUT/'timing').glob('*.json')}
    for t in timing.values():assert t['complete'] and t['fingerprint']==fp
    complete=len(done)==2200 and len(timing)==2
    if require_complete:assert complete
    preparation={n:json.loads((OUT/'source_refiners'/n/'COMPLETE.json').read_text()) for n in PROFILES if (OUT/'source_refiners'/n/'COMPLETE.json').exists()}
    result=dict(complete=complete,accuracy_complete=len(done)==2200,full_raw_audit=True,completed=len(done),expected=2200,source_preparation=preparation,
                reused=sum(bool(json.loads((directory(j)/'summary.json').read_text()).get('reused_pilot')) for j in done),
                fingerprint=fp,protocol=CFG,panels=panels,comparisons=comparisons,paired_ccn_intervals=intervals,
                transition_rows=sequences,timing=timing,generated_utc=now())
    atomic(OUT/'aggregate.json',result)
    for filename,rows in [('per_condition.csv',records),('per_transition_segment.csv',sequences)]:
        if rows:
            keys=list(dict.fromkeys(k for r in rows for k in r))
            with (OUT/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    lines=['# DART independent implementation campaign','',f'Audited accuracy jobs: {len(done)}/2200. Isolated timing cells: {len(timing)}/2.','',CFG['qualification'],'',
           'DART is BNAdapt plus the source-trained prediction refiner. Independent paper implementation, not author code. No output EM or test-time optimizer. Source checkpoints are reused; ordering seeds are not source-training replicas.','',
           '| Method | Profile | Phase | Domain | Order | Accuracy % | Balanced % | Completed/expected |','|---|---|---|---|---|---:|---:|---:|']
    for r in panels:lines.append(f"| {r['method']} | {r['profile']} | {r['phase']} | {r['domain']} | {r['regime']} | {100*r['accuracy']:.2f} | {100*r['balanced_accuracy']:.2f} | {r['completed']}/{r['expected']} |")
    lines+=['','## Paired comparison with saved CCN','','| Method | Profile | Order | Difference pp | 95% family interval | Families won / 15 |','|---|---|---|---:|---|---:|']
    for r in intervals:lines.append(f"| {r['method']} | {r['profile']} | {r['regime']} | {r['difference_pp']:+.2f} | [{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}] | {r['families_won']} |")
    lines+=['','Complete-panel comparisons with every existing baseline are in aggregate.json. Transition rows include paired fresh-reset accuracy on identical pixels.','',
            'Tiny clean validation is an independent cohort. VGG is severity5 only. BN uses batch statistics while dropout is disabled. Source-only refiner settings were fixed before target evaluation; no target-based tuning.','',
            'Timing identifies its actual device. New L40 timing cannot be directly pooled with old A100 measurements. Source training/calibration costs differ by method and are not included in online latency.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');a=p.parse_args()
    r=report(a.require_complete);print(json.dumps(dict(complete=r['complete'],completed=r['completed'],expected=2200)),flush=True)
