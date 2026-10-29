"""Audit raw predictions and aggregate by corruption/level, then fold/stream."""
from collections import defaultdict
from audio_v1.common import *
from audio_v1.benchmark import metrics

def run():
    rows=[]
    for ds,fold in job_list():
        base=OUT/job_name(ds,fold);done=json.loads((base/'COMPLETE.json').read_text());assert done['complete'] and done['conditions']==done['expected']
        files=list(base.glob('*/summary.json'));assert len(files)==done['expected']
        for path in files:
            r=json.loads(path.read_text());rawpath=path.parent/'predictions.npz';assert digest(rawpath)==r['raw_sha256']
            with np.load(rawpath) as raw:
                for score,key in [('native','logits'),('output_em','output_em_logits'),('hybrid_shared_prior','hybrid_shared_prior_logits'),('source_shared_input','source_logits')]:
                    if key in raw:
                        m=metrics(raw['labels'],raw[key].argmax(1),classes(ds));assert m==r['scores'][score]
            rows.append(r)
    groups=defaultdict(list)
    for r in rows:
        for readout,s in r['scores'].items():groups[(r['dataset'],r['regime'],r['method'],readout,r['corruption']=='clean')].append(s)
    agg=[]
    for key,ss in sorted(groups.items()):
        ds,regime,method,readout,clean=key
        agg.append(dict(dataset=ds,regime=regime,method=method,readout=readout,clean=clean,accuracy=float(np.mean([s['accuracy'] for s in ss])),macro_f1=float(np.mean([s['macro_f1'] for s in ss])),conditions=len(ss)))
    matched={(r['dataset'],r['fold'],r['corruption'],r['level'],r['regime'],r['stream_seed'],r['method']):r for r in rows}
    contrasts=[]
    for ds in ('speech','urban'):
        for regime in CFG['regimes']:
            for baseline in [m for m in CFG['methods'] if m!='ccn']+['hybrid_shared_prior','source_shared_input']:
                clusters=defaultdict(list)
                for r in rows:
                    if r['dataset']!=ds or r['regime']!=regime or r['method']!='ccn' or r['corruption']=='clean':continue
                    if baseline in ('hybrid_shared_prior','source_shared_input'):other=r['scores'][baseline]['accuracy']
                    else:
                        key=(ds,r['fold'],r['corruption'],r['level'],regime,r['stream_seed'],baseline);other=matched[key]['scores']['native']['accuracy']
                    cluster=r['fold'] if ds=='urban' else r['corruption'];clusters[cluster].append(r['scores']['native']['accuracy']-other)
                values=np.asarray([np.mean(v) for v in clusters.values()]);rng=np.random.default_rng(1701);boot=rng.choice(values,(10000,len(values)),replace=True).mean(1)
                contrasts.append({'dataset':ds,'regime':regime,'baseline':baseline,'ccn_minus_baseline_pp':100*float(values.mean()),'cluster_bootstrap_95_pp':(100*np.quantile(boot,[.025,.975])).tolist(),'cluster_unit':'held-out fold' if ds=='urban' else 'corruption type','clusters':len(values)})
    atomic_json(OUT/'aggregate.json',{'raw_conditions':len(rows),'rows':agg,'paired_native_contrasts':contrasts,'limits':['One source seed; three stream order seeds are not independent model trainings.','Bootstrap intervals are conditional on these checkpoints and corruption families; Urban training folds overlap, so fold resampling is descriptive.','UrbanSound8K uses ten test folds with rotating validation fold and recording-overlap purging; different from DHAuDS published split.','Audio TRIBE/TTN augmentation and AMAuT online objective are documented ports.','Corruption levels retain author constants, whose SNR ranges overlap; level2 is not guaranteed harder.','Timing excludes waveform decoding/frontend and is not isolated end-to-end latency.','Output EM is a separate established extension, not the proposed normalization contribution.']})
    lines=['# Audio CCN study','',f'Audited {len(rows)} complete raw conditions.','', '| Dataset | Order | Method | Readout | Accuracy | Macro-F1 |','|---|---|---|---|---:|---:|']
    for r in agg:
        if not r['clean']:lines.append(f"| {r['dataset']} | {r['regime']} | {r['method']} | {r['readout']} | {100*r['accuracy']:.2f}% | {100*r['macro_f1']:.2f}% |")
    lines+=['','Clean outcomes, fold-level evidence and limitations are retained in aggregate.json and raw condition files.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':run()
