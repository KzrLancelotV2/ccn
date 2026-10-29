import argparse,json
from .common import *
from .benchmark import jobs,path_for,verify

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--require-complete',action='store_true');a=ap.parse_args();frozen();identity=sha(OUT/'FROZEN.json')
    rows=[];missing=[]
    for j in jobs():
        if path_for(j).exists():rows.append(verify(j,identity) if a.require_complete else json.loads(path_for(j).read_text()))
        else:missing.append(j)
    if a.require_complete:assert not missing,f'{len(missing)} missing'
    groups={}
    for method in CFG['methods']:
        groups[method]={}
        for regime in CFG['evaluation']['regimes']:
            part=[r for r in rows if r['job']['method']==method and r['job']['regime']==regime]
            entry={}
            for kind in ('corrupted','clean'):
                selected=[r for r in part if (r['job']['corruption']=='clean')==(kind=='clean')]
                required=3 if kind=='clean' else 225
                readouts=sorted(set(n for r in selected for n in r['metrics']))
                entry[kind]=dict(complete=len(selected)==required,completed=len(selected),expected=required,
                    metrics={n:{metric:float(np.mean([r['metrics'][n][metric] for r in selected])) for metric in ('accuracy','balanced_accuracy')} for n in readouts} if len(selected)==required else {})
            groups[method][regime]=entry
    pairs={}
    for regime in CFG['evaluation']['regimes']:
        c={ (r['job']['corruption'],r['job']['severity'],r['job']['seed']):r for r in rows if r['job']['method']=='ccn' and r['job']['regime']==regime and r['job']['corruption']!='clean'}
        if len(c)!=225:continue
        pairs[regime]={}
        for other in ['matched_prior_hybrid']+[m for m in CFG['methods'] if m!='ccn']:
            b=c if other=='matched_prior_hybrid' else {(r['job']['corruption'],r['job']['severity'],r['job']['seed']):r for r in rows if r['job']['method']==other and r['job']['regime']==regime and r['job']['corruption']!='clean'}
            if set(c)!=set(b):continue
            diffs=np.asarray([np.mean([100*(c[k]['metrics']['native']['accuracy']-b[k]['metrics']['matched_prior_hybrid' if other=='matched_prior_hybrid' else 'native']['accuracy']) for k in c if k[0]==corruption]) for corruption in CFG['corruptions']])
            rng=np.random.default_rng(20261025);boot=diffs[rng.integers(0,15,size=(10000,15))].mean(1)
            pairs[regime][other]=dict(delta_pp=float(diffs.mean()),ci95_pp=np.quantile(boot,[.025,.975]).tolist(),corruption_deltas_pp=dict(zip(CFG['corruptions'],diffs.tolist())),unit='corruption family; conditional on one checkpoint')
    result=dict(protocol=CFG,fingerprint=identity,completed=len(rows),expected=6840,complete=not missing,full_raw_audit=a.require_complete,groups=groups,paired_native_differences=pairs,updated_utc=now())
    caveat=OUT/'checkpoint_validation_disposition.json'
    if caveat.exists():result['checkpoint_validation_disposition']=json.loads(caveat.read_text())
    atomic(OUT/'aggregate.json',result)
    lines=['# Tiny ImageNet-C frozen confirmation study','',f'Completed {len(rows)}/6840 method-stream conditions. Full raw audit: {a.require_complete}.',
        '', 'Main CCN uses native predictions, calibrated internal EM, Balanced BN warmup, alpha=0.5. No target tuning. Each complete corruption mean has 225 conditions. Partial means are suppressed.', '']
    if caveat.exists():
        lines.extend(['Checkpoint reproduction caveat: both the released upstream model/validation loader and our port obtain 63.98% on all 10,000 official validation images, with identical predictions and preprocessing. The checkpoint metadata says 64.13%; the original 0.10pp tolerance failed. Evaluation proceeds under a recorded validation-policy amendment, preserving this discrepancy and all scientific settings. No model or hyperparameters were selected against validation or corruption results.',''])
    for kind,readout,title in [('corrupted','native','Native corruption accuracy'),('clean','native','Clean test accuracy'),('corrupted','output_em','Separate common output-EM extension')]:
        lines.extend([f'## {title}','','| Method | Shuffled | Class-sorted | Moderate |','|---|---:|---:|---:|'])
        for method in CFG['methods']:
            values=[]
            for regime in CFG['evaluation']['regimes']:
                g=groups[method][regime][kind];values.append(f"{100*g['metrics'][readout]['accuracy']:.2f}%" if g['complete'] else f"pending ({g['completed']}/{g['expected']})")
            lines.append('| '+method+' | '+' | '.join(values)+' |')
        lines.append('')
    lines+=['## Limits','','One released ResNet-18 checkpoint; seeds change streams, not model training. All 10000 Tiny-C identities are paired to original clean test images (not the validation set). Moderate streams use fewer images. Source preparation budgets differ. TTN/Hybrid are independent reproductions. Concurrency makes pipeline durations unsuitable for isolated latency claims. Audio and full ImageNet remain paused. Full logits, labels, ordered identities and internal CCN priors are retained.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
