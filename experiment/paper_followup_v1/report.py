"""Raw-audited bounded follow-up report; preserves distinct datasets/cohorts/scopes."""
import csv,json
from collections import defaultdict
import numpy as np
from .common import *

def paired_interval(values):
    a=np.asarray(values);rng=np.random.default_rng(20261026);boot=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(1)
    return dict(delta_pp=float(a.mean()),ci95_pp=np.quantile(boot,[.025,.975]).tolist(),unit='corruption families; one fixed checkpoint, order seeds averaged')

def main():
    fp=identity();clean=[verify(path_for('clean',j),fp) for j in clean_jobs()];backbone=[verify(path_for('backbone',j),fp) for j in backbone_jobs()]
    assert len(clean)==90 and len(backbone)==360
    conditions=defaultdict(dict);detailed=[]
    for r in backbone:
        j=r['job'];k=(j['corruption'],j['regime'],j['seed'])
        assert not set(conditions[k])&set(r['metrics']);conditions[k].update(r['metrics'])
        for name,m in r['metrics'].items():detailed.append(dict(dataset='cifar10',architecture='mobilenetv2_x1_0',method=name,**j,**m))
    means={};contrasts={}
    names=CFG['backbone']['new_readouts']
    for reg in CFG['backbone']['regimes']:
        subset=[m for (c,r,s),m in conditions.items() if r==reg];assert len(subset)==45
        means[reg]={name:{field:float(np.mean([m[name][field] for m in subset])) for field in ['accuracy','balanced_accuracy']} for name in names}
        contrasts[reg]={}
        for name in names:
            if name=='ccn':continue
            values=[np.mean([100*(conditions[c,reg,s]['ccn']['accuracy']-conditions[c,reg,s][name]['accuracy']) for s in CFG['backbone']['seeds']]) for c in CFG['backbone']['corruptions']]
            contrasts[reg][name]=paired_interval(values)
    clean_means={}
    for reg in CFG['clean_tiny']['regimes']:
        clean_means[reg]={}
        for name in CFG['clean_tiny']['methods']:
            rs=[r for r in clean if r['job']['regime']==reg and r['job']['method']==name];assert len(rs)==3
            clean_means[reg][name]={field:float(np.mean([r['metrics']['native'][field] for r in rs])) for field in ['accuracy','balanced_accuracy']}
    feature_rows=[]
    for j in feature_jobs():
        p=OUT/'mechanism/features'/key(j)/'summary.json';r=json.loads(p.read_text())
        assert r['complete'] and r['fingerprint']==fp and r['prediction_mismatches']==0 and r['raw_sha256']==sha(p.parent/'moments.npz')
        feature_rows.extend([dict(**j,**v) for v in r['records']])
    assert len(feature_rows)==288
    prior=json.loads((OUT/'mechanism/prior_analysis.json').read_text());assert prior['complete'] and prior['fingerprint']==fp and prior['csv_sha256']==sha(OUT/'mechanism/prior_batches.csv')
    grouped=defaultdict(list)
    for r in feature_rows:grouped[r['dataset'],r['regime'],r['layer']].append(r)
    feature_means=[]
    for (ds,reg,layer),rs in grouped.items():
        row=dict(dataset=ds,regime=reg,layer=layer,batches=len(rs))
        for field in ['corrupted_source_distance','ccn_distance','clean_separation','corrupted_source_separation','ccn_separation']:
            values=[r[field] for r in rs if r[field] is not None];row[field]=float(np.mean(values)) if values else None;row[field+'_valid_batches']=len(values)
        row['fraction_distance_improved']=float(np.mean([r['ccn_distance']<r['corrupted_source_distance'] for r in rs]));feature_means.append(row)
    for file,rows in [('mobilenet_per_condition.csv',detailed),('feature_diagnostics.csv',feature_rows)]:
        with (OUT/file).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(complete=True,full_raw_audit=True,protocol=CFG,fingerprint=fp,mobilenet_means=means,mobilenet_paired_contrasts=contrasts,
        tiny_independent_clean_means=clean_means,prior_analysis=prior['groups'],feature_means=feature_means,
        counts=dict(mobilenet_streams=90,mobilenet_dispatch_bundles=360,mobilenet_method_streams=540,matched_hybrid_controls=90,tiny_clean_method_streams=90,feature_batches=96),
        limits=['Independent Tiny official validation cohort; no clean-corruption identity pairing claim.',
            'MobileNet CIFAR10 severity5 only, fixed checkpoint and three order seeds; not independent model training seeds.',
            'Feature/prior analysis is post-hoc descriptive CIFAR evidence, not causal proof; single-class batches have no separation ratio.',
            'No target tuning or alpha changes; source calibration images may have been used to train the released source model.'],completed_utc=now())
    atomic(OUT/'aggregate.json',result)
    lines=['# Paper follow-up results','', 'All requested bounded follow-up conditions passed raw-file and metric auditing.','',
        '## MobileNetV2 on CIFAR-10-C','', 'All15 corruptions, severity5, B64, seeds101/202/303. Native outputs; one source checkpoint.','',
        '| Method | Shuffled | Class-sorted |','|---|---:|---:|']
    for n in names:lines.append('| '+n+' | '+' | '.join(f"{100*means[r][n]['accuracy']:.2f}%" for r in CFG['backbone']['regimes'])+' |')
    lines+=['','## Tiny ImageNet independent clean cohort','','Official labeled validation images; these are NOT paired Tiny-C clean test identities. Old clean_0 results remain quarantined.','',
            '| Method | Shuffled | Class-sorted | Moderate |','|---|---:|---:|---:|']
    for n in CFG['clean_tiny']['methods']:lines.append('| '+n+' | '+' | '.join(f"{100*clean_means[r][n]['accuracy']:.2f}%" for r in CFG['clean_tiny']['regimes'])+' |')
    lines+=['','## Mechanism analysis','','See prior_analysis in aggregate.json, mechanism/prior_batches.csv, feature_diagnostics.csv and preserved per-batch moments. Report both improvements and failures; feature-distance reduction is not sufficient evidence of classification benefit.','','## Limits','']+[f'- {v}' for v in result['limits']]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result['counts']),flush=True)
if __name__=='__main__':main()
