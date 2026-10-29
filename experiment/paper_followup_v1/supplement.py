"""Assemble existing CIFAR evidence; no model inference and no benchmark reruns."""
import csv,json
from collections import defaultdict
import numpy as np
from .common import *
from .report import paired_interval
from src.vision_study import key as oldkey,reused_results,fingerprint as oldfp

def write_csv(path,rows):
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    identity();folder=OUT/'supplement';folder.mkdir(exist_ok=True)
    methods=['source','batch_bn','ttn','hybrid_ttn','balanced_bn','unmix_tns','tent','eata','tribe'];reuse=reused_results();rows=[];matched={}
    matrix=json.loads((ROOT/'manifests/vision_matrix.json').read_text());fingerprint=oldfp()
    for j in matrix:
        if j['dataset'] not in ['cifar10','cifar100'] or j['architecture']!='resnet20' or j['method'] not in methods:continue
        p=ROOT/'results/vision_v1'/oldkey(j)/'summary.json'
        if p.exists():
            r=json.loads(p.read_text());assert r['fingerprint']==fingerprint and r['complete_condition'] and r['job']==j
            raw=p.parent/'predictions.npz';assert sha(raw)==r['predictions_sha256']
            with np.load(raw,allow_pickle=False) as a:
                target=r.get('new_native_metrics',r['metrics']['native']) if r.get('native_readout_reused') else r['metrics']['native']
                assert abs((a['native']==a['labels']).mean()-target['accuracy'])<1e-12
            evidence=str(p);digest=sha(p)
        else:
            r=reuse[oldkey(j)];assert r['complete_condition'] and r['reused'];evidence='audited legacy export';digest=sha(ROOT/'manifests/legacy_results.json.gz')
        row=dict(**j,**r['metrics']['native'],stream_sha256=r['stream_sha256'],evidence=evidence,evidence_sha256=digest)
        rows.append(row);matched[j['dataset'],j['regime'],j['corruption'],j['severity'],j['seed'],j['method']]=row
    assert len(rows)==12312
    for p in sorted((ROOT/'results/ccn_final_output_v1/ablations').glob('*/summary.json')):
        r=json.loads(p.read_text());j=r['job']
        if j['dataset'] not in ['cifar10','cifar100'] or j['architecture']!='resnet20':continue
        assert r['complete'];raw=Path(r['raw_path']);assert sha(raw)==r['raw_sha256']
        with np.load(raw,allow_pickle=False) as a:
            m=metrics(a['no_output_em'],a['labels']);assert all(abs(m[k]-r['metrics']['no_output_em'][k])<1e-12 for k in m)
        j={**j,'method':'ccn_current_native'}
        row=dict(**j,**m,stream_sha256=r['stream_sha256'],evidence=str(p),evidence_sha256=sha(p));rows.append(row)
        matched[j['dataset'],j['regime'],j['corruption'],j['severity'],j['seed'],'ccn']=row
    assert sum(r['method']=='ccn_current_native' for r in rows)==1368
    columns=['dataset','architecture','method','corruption','severity','regime','seed','accuracy','balanced_accuracy','stream_sha256','evidence','evidence_sha256']
    write_csv(folder/'cifar_native_per_condition.csv',[{k:r[k] for k in columns} for r in rows])
    contrasts=[]
    for ds in ['cifar10','cifar100']:
        for reg in ['shuffled','class_sorted','moderate']:
            for method in methods:
                diffs=[]
                for c in CFG['backbone']['corruptions']:
                    d=[]
                    for sev in range(1,6):
                        for seed in [101,202,303]:
                            a=matched[ds,reg,c,sev,seed,'ccn'];b=matched[ds,reg,c,sev,seed,method]
                            assert a['stream_sha256']==b['stream_sha256'];d.append(100*(a['accuracy']-b['accuracy']))
                    diffs.append(np.mean(d))
                contrasts.append(dict(dataset=ds,regime=reg,baseline=method,**paired_interval(diffs)))
    atomic(folder/'cifar_native_paired_intervals.json',dict(contrasts=contrasts,scope='15 corruptions x5 severities x3 order seeds; fixed R20 checkpoint',source_csv_sha256=sha(folder/'cifar_native_per_condition.csv')))
    # Historical supplementary methods remain separately labeled, never current CCN.
    ledger_path=ROOT/'reference/native_migration/migration_ledger.json';ledger=json.loads(ledger_path.read_text());old=dict(ledger['completed'])
    for p in (ROOT/'reference/native_migration/outputs/research/results/gradient_baselines_native_v2').glob('cifar*.json'):
        r=json.loads(p.read_text());assert r['config_sha256']==ledger['config_sha256'];raw=p.with_suffix('.npz');assert sha(raw)==r['raw_sha256']
        with np.load(raw,allow_pickle=False) as a:
            for m in r['metrics']:
                pred=a['predictions'][a['method_names'].tolist().index(m['method'])];assert abs((pred==a['labels']).mean()-m['accuracy'])<1e-12
        old[p.stem]=r
    assert len(old)==1368
    historical=[]
    for key,r in old.items():
        for m in r['metrics']:
            if r['architecture']!='resnet56' and m['method']!='tent_sgd':continue
            historical.append(dict(dataset=r['dataset'],architecture=r['architecture'],corruption=r['corruption'],severity=r['severity'],regime=r['regime'],seed=r['seed'],method=m['method'],accuracy=m['accuracy'],raw_sha256=r['raw_sha256'],status='historical baseline, not current CCN'))
    write_csv(folder/'historical_r56_and_tent_sgd.csv',historical)
    atomic(folder/'COMPLETE.json',dict(complete=True,native_conditions=len(rows),paired_contrasts=len(contrasts),historical_records=len(historical),
        provenance='Local raw predictions were audited at export; remote raw files replayed here; all original artifacts retained.',
        files={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='COMPLETE.json'},completed_utc=now()))
    print('EXISTING_CIFAR_SUPPLEMENT_COMPLETE',len(rows),len(contrasts),flush=True)
if __name__=='__main__':main()
