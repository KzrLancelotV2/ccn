"""Independent recomputation of saved diagnostic arrays, without GPU inference."""
from pathlib import Path
import csv, hashlib, json, sys
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
OUT=ROOT/'results/composition_mechanism_20261111'
P=json.loads((HERE/'protocol.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dist(m,v,rm,rv,sv):
    return np.sqrt(((m-rm)**2+(np.sqrt(v)-np.sqrt(rv))**2).sum(-1)/sv.sum())

def run():
    complete=json.loads((OUT/'COMPLETE.json').read_text());fp=sha(OUT/'FROZEN.json')
    assert complete['fingerprint']==fp and complete['batches']==4800
    frozen=json.loads((OUT/'FROZEN.json').read_text())
    for n,h in frozen['files'].items():assert sha(ROOT/n)==h,n
    allrows=[];audited=0;max_error=0.;max_prior_error=0.;files={}
    metrics=['clean_reference_error','false_update','paired_transfer_error','paired_blended_error','scale_error','offset_error','paired_signal','prior_l1']
    for ds in P['datasets']:
        plan=np.load(OUT/f'{ds}_schedule.npz',allow_pickle=False)
        clean=np.load(OUT/f'{ds}_clean_moments.npz',allow_pickle=False)
        lookup={int(i):j for j,i in enumerate(clean['indices'])}
        positions=np.array([[lookup[int(i)] for i in ids] for ids in plan['indices']])
        for domain in ['clean']+P['corruptions']:
            cell=OUT/f'{ds}__{domain}'
            assert sha(cell/'COMPLETE.json')==complete['cells'][cell.name]
            marker=json.loads((cell/'COMPLETE.json').read_text());assert marker['fingerprint']==fp
            for n,h in marker['files'].items():assert sha(cell/n)==h
            z=np.load(cell/'measurements.npz',allow_pickle=False)
            df=pd.read_csv(cell/'metrics.csv')
            assert len(df)==1800 and np.array_equal(z['indices'],plan['indices'])
            assert len(np.unique(plan['anchors']))==10
            K=z['true_priors'].shape[1]
            truth=np.stack([np.bincount(y,minlength=K)/64 for y in z['labels']])
            np.testing.assert_array_equal(truth,z['true_priors'])
            for j,ids in enumerate(z['indices']):
                assert len(set(ids))==64
                prefix=plan['prefixes'][P['seeds'].index(int(plan['seeds'][j]))]
                assert not set(ids)&set(prefix)
            # Reimplement source-calibrated EM in float64 from saved raw logits.
            ll=z['logits'].astype(float)/float(z['temperature']);ll-=ll.max(-1,keepdims=True)
            probabilities=np.exp(ll);probabilities/=probabilities.sum(-1,keepdims=True)
            q=np.full((150,K),1/K)
            for _ in range(10):
                responsibilities=probabilities*q[:,None,:]
                responsibilities/=responsibilities.sum(-1,keepdims=True)
                q=(responsibilities.sum(1)+1/K)/65
            error=float(abs(q-z['estimated_priors']).max());max_prior_error=max(max_prior_error,error)
            np.testing.assert_allclose(q,z['estimated_priors'],atol=3e-6,rtol=3e-5)
            for li,layer in enumerate(P['layers']):
                np.testing.assert_allclose(z[f'clean_L{li}'],clean[f'L{li}'][positions].mean(1),atol=1e-12)
                if domain=='clean':np.testing.assert_array_equal(z[f'clean_L{li}'],z[f'target_L{li}'])
                cm=z[f'clean_L{li}'][:,0];cv=np.maximum(z[f'clean_L{li}'][:,1]-cm*cm,1e-8)
                tm=z[f'target_L{li}'][:,0];tv=np.maximum(z[f'target_L{li}'][:,1]-tm*tm,1e-8)
                sm=z[f'source_mean_L{li}'];sv=z[f'source_var_L{li}']
                pm=z[f'class_mean_L{li}'];pq=z[f'class_second_L{li}']
                pa=np.sqrt(tv/cv);pb=tm-pa*cm;expected_m=pa*sm+pb;expected_v=pa**2*sv
                for method in P['branches']:
                    if method=='source_bn':rm=np.broadcast_to(sm,tm.shape);rv=np.broadcast_to(sv,tv.shape)
                    else:
                        mixture=np.full((150,K),1/K) if method=='uniform_reference' else z['estimated_priors'] if method=='ccn_estimated' else truth
                        rm=mixture@pm;rv=np.maximum(mixture@pq-rm**2,1e-8)
                    scale=np.sqrt(tv/rv);offset=tm-scale*rm
                    transferred_m=tm+scale*(sm-rm);transferred_v=tv*sv/rv
                    effective_m=(sm+transferred_m)/2;effective_v=(sv+transferred_v)/2
                    recomputed={
                        'clean_reference_error':dist(rm,rv,cm,cv,sv),
                        'false_update':dist(effective_m,effective_v,sm,sv,sv),
                        'paired_transfer_error':dist(transferred_m,transferred_v,expected_m,expected_v,sv),
                        'paired_blended_error':dist(effective_m,effective_v,(sm+expected_m)/2,(sv+expected_v)/2,sv),
                        'scale_error':np.sqrt(((scale-pa)**2).mean(-1)),
                        'offset_error':np.sqrt(((offset-pb)**2).sum(-1)/sv.sum()),
                        'paired_signal':dist(expected_m,expected_v,sm,sv,sv),
                        'prior_l1':abs(z['estimated_priors']-truth).sum(-1)
                    }
                    saved=df[(df.layer==layer)&(df.method==method)].reset_index(drop=True)
                    assert len(saved)==150
                    np.testing.assert_array_equal(saved.seed,plan['seeds']);np.testing.assert_array_equal(saved.anchor,plan['anchors'])
                    np.testing.assert_array_equal(saved.level,plan['levels'])
                    np.testing.assert_allclose(saved.dominant,truth.max(-1),atol=1e-12)
                    for key,val in recomputed.items():
                        max_error=max(max_error,float(abs(saved[key]-val).max()))
                        np.testing.assert_allclose(saved[key],val,atol=1e-10,rtol=1e-9)
                    audited+=len(saved)
            allrows.append(df)
            for n in ['measurements.npz','metrics.csv','COMPLETE.json']:files[f'{cell.name}/{n}']=sha(cell/n)
            print('audited',cell.name,flush=True)
    assert audited==57600
    allrows=pd.concat(allrows,ignore_index=True)
    allrows.to_csv(OUT/'all_metrics.csv',index=False)
    report=dict(complete=True,fingerprint=fp,audited_rows=audited,batches=4800,domains=32,
        independent_max_metric_error=max_error,max_prior_float64_vs_gpu_error=max_prior_error,
        all_feature_and_warmup_assets_unchanged=True,all_clean_identity_and_prefix_disjoint_checks=True,
        files=files,all_metrics_sha256=sha(OUT/'all_metrics.csv'))
    (OUT/'AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
    names=['COMPLETE.json','FROZEN.json','VALIDATION.json','AUDIT.json','all_metrics.csv','status.json']
    names += [f'{ds}_{suffix}' for ds in P['datasets'] for suffix in ['schedule.npz','PARITY.json']]
    with ZipFile(OUT/'compact_export.zip','w',ZIP_DEFLATED) as z:
        for n in names:z.write(OUT/n,n)
        for cell in complete['cells']:z.write(OUT/cell/'COMPLETE.json',cell+'/COMPLETE.json')
        for n in ['run.py','audit.py','protocol.json']:z.write(HERE/n,'code/'+n)
    print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2))
    print('EXPORT_SHA256',sha(OUT/'compact_export.zip'),flush=True)

if __name__=='__main__':run()
