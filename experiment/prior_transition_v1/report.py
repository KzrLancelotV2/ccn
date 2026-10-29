import argparse,csv
from collections import defaultdict
from .common import *

def report(require=False):
    fp=identity(); rows=[]; missing=[]; prior=[]
    for j in jobs():
        if not (directory(j)/'summary.json').exists():missing.append(j);continue
        m=verify(j,fp)
        for name, phases in m['metrics'].items():
            for v in phases: rows.append(dict(**j,method=name,**v))
        if j['group']=='ccn_bundle':
            with np.load(directory(j)/'predictions.npz',allow_pickle=False) as a:
                for mode in ['continuous','reset']:
                    for phase in range(3):
                        y=a['labels'][phase]; q=a[mode+'_priors'][phase]
                        true=np.stack([np.bincount(y[i:i+B],minlength=q.shape[1])/B for i in range(0,N,B)])
                        prior.append(dict(**j,mode=mode,phase=phase,mean_tv=float(np.abs(q-true).sum(-1).mean()/2)))
    if require:assert not missing,missing
    groups=[]
    for ds in CFG['datasets']:
        for method in sorted({r['method'] for r in rows}):
            for phase in range(3):
                rs=[r for r in rows if r['dataset']==ds and r['method']==method and r['phase']==phase]
                if rs:groups.append(dict(dataset=ds,method=method,phase=phase,streams=len(rs),continuous_accuracy=float(np.mean([r['continuous']['accuracy'] for r in rs])),reset_accuracy=float(np.mean([r['reset']['accuracy'] for r in rs])),difference_pp=float(np.mean([r['difference_pp'] for r in rs]))))
    result=dict(complete=not missing,full_raw_audit=True,fingerprint=fp,protocol=CFG,jobs=len(jobs())-len(missing),missing=missing,groups=groups,records=rows,prior_records=prior,limits=CFG['reporting'])
    atomic(OUT/'aggregate.json',result)
    lines=['# Class-prior transition diagnostic','',CFG['reporting'],'','|Dataset|Method|Phase|Continuous accuracy %|Reset accuracy %|Difference pp|','|---|---|---|---:|---:|---:|']
    for g in groups:lines.append(f"|{g['dataset']}|{g['method']}|{CFG['stream']['phases'][g['phase']]}|{100*g['continuous_accuracy']:.2f}|{100*g['reset_accuracy']:.2f}|{g['difference_pp']:+.2f}|")
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    with (OUT/'per_phase.csv').open('w',newline='') as f:
        fields=['dataset','corruption','seed','method','phase','continuous_accuracy','reset_accuracy','difference_pp'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({**{n:r[n] for n in fields if n not in ['continuous_accuracy','reset_accuracy']},'continuous_accuracy':r['continuous']['accuracy'],'reset_accuracy':r['reset']['accuracy']})
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');a=p.parse_args();report(a.require_complete)
