"""Full raw audit and paired corruption-family intervals for the fixed VGG study."""
import csv
from collections import defaultdict
from .common import *

def main():
    fp=identity();rows=[verify(path_for('backbone',j),fp) for j in backbone_jobs()]
    assert len(rows)==360
    conditions=defaultdict(dict);detail=[]
    for r in rows:
        j=r['job'];k=(j['corruption'],j['regime'],j['seed'])
        assert not set(conditions[k])&set(r['metrics']);conditions[k].update(r['metrics'])
        for n,m in r['metrics'].items():detail.append(dict(architecture='vgg16_bn',method=n,**j,**m))
    c=CFG['backbone'];names=c['new_readouts'];means={};contrasts={}
    assert len(conditions)==90
    for reg in c['regimes']:
        subset=[m for (co,r,s),m in conditions.items() if r==reg];assert len(subset)==45
        assert all(set(m)==set(names) for m in subset)
        means[reg]={n:{f:float(np.mean([m[n][f] for m in subset])) for f in ['accuracy','balanced_accuracy']} for n in names}
        contrasts[reg]={}
        for n in names:
            if n=='ccn':continue
            a=np.asarray([np.mean([100*(conditions[co,reg,s]['ccn']['accuracy']-conditions[co,reg,s][n]['accuracy']) for s in c['seeds']]) for co in c['corruptions']])
            rng=np.random.default_rng(20261026);boot=a[rng.integers(0,len(a),(10000,len(a)))].mean(1)
            contrasts[reg][n]=dict(delta_pp=float(a.mean()),ci95_pp=np.quantile(boot,[.025,.975]).tolist(),unit='corruption families; order seeds averaged, one source checkpoint')
    with (OUT/'per_condition.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(detail[0]));w.writeheader();w.writerows(detail)
    result=dict(complete=True,full_raw_audit=True,protocol=CFG,fingerprint=fp,means=means,paired_contrasts=contrasts,
        counts=dict(streams=90,dispatch_bundles=360,method_streams=540,matched_hybrid_controls=90),limitations=c['limits'],
        fisher_order_correction=c['moments'],completed_utc=now())
    atomic(OUT/'aggregate.json',result)
    lines=['# VGG16-BN additional-backbone results','','CIFAR-10-C, all15 corruptions, severity5, batch64, three ordering seeds. Native outputs.','',
        '| Method | Shuffled | Class-sorted |','|---|---:|---:|']
    for n in names:lines.append('| '+n+' | '+' | '.join(f"{100*means[r][n]['accuracy']:.2f}%" for r in c['regimes'])+' |')
    lines+=['','## Interpretation limits','',c['limits'],'',c['moments'],'','No claim that VGG success, if observed, overturns the preserved sorted-MobileNet failure.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result['counts']),flush=True)
if __name__=='__main__':main()
