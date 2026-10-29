"""Audit raw predictions, distinguish panels, and report negative findings too."""
import argparse,collections,json
import numpy as np
from .common import *

def interval(values):
    a=np.asarray(values);rng=np.random.default_rng(20261025)
    z=a[rng.integers(len(a),size=(10000,len(a)))].mean(1)
    return [float(x) for x in np.quantile(z,[.025,.975])]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--require-complete',action='store_true');args=ap.parse_args()
    identity=frozen();rows=[];missing=[]
    for j in matrix():
        path=OUT/'conditions'/key(j)/'summary.json'
        if not path.exists():missing.append(j);continue
        r=verify(path,identity);assert r['job']==j;rows.append(r)
    timings=[];missing_timing=[]
    for ds in CFG['datasets']:
        for method in CFG['timing']['methods']:
            path=OUT/'timing'/f'{ds}__{method}.json'
            if path.exists():
                r=json.loads(path.read_text());assert r['complete'] and r['fingerprint']==identity;timings.append(r)
            else:missing_timing.append(dict(dataset=ds,method=method))
    if args.require_complete:assert not missing and not missing_timing,(len(missing),len(missing_timing))
    groups=collections.defaultdict(list)
    for row in rows:
        j=row['job'];domain='clean' if j['corruption']=='clean' else 'corruptions'
        for variant,m in row['metrics'].items():groups[(j['phase'],j['dataset'],j['regime'],j['batch_size'],domain,variant)].append((j,m))
        if j['phase']=='core' and j['seed']==101 and j['corruption'] in CFG['sensitivity']['corruptions']:
            for source,name in [('reference_ccn','ccn'),('reference_hybrid','matched_hybrid'),('reference_warmup','warmup_only'),('reference_source','source')]:
                if source in row['metrics']:groups[('sensitivity_reference',j['dataset'],j['regime'],64,domain,name)].append((j,row['metrics'][source]))
    summary=[];lines=['# Focused native CCN CIFAR study','',
        f'Audited {len(rows)}/256 condition bundles and {len(timings)}/20 timing measurements. Five-severity main benchmark tables are reused from the completed study; the new core ablations use severity five.','',
        'CCN remains fixed at alpha 0.5 with native predictions. Temperature calibration, EM and Balanced BN are credited existing ingredients. Sensitivity outcomes do not select a new method.','']
    baseline_path=ROOT/'results/vision_v1/CIFAR_BASELINES_aggregate.json'
    baseline_source=None
    if baseline_path.exists():
        base=json.loads(baseline_path.read_text());assert base['complete']
        adopted=json.loads((ROOT/'results/ccn_final_output_v1/aggregate.json').read_text())
        lines+=['## Reused complete native benchmark','','| Dataset | Order | Method | Accuracy | Conditions |','|---|---|---|---:|---:|']
        for r in base['tables']:lines.append(f'| {r["dataset"]} | {r["regime"]} | {r["method"]} | {r["native"]:.3f}% | {r["cells"]} |')
        for g in adopted['groups']:
            if g['domain']!='corruptions':continue
            m=g['methods']['no_output_em'];lines.append(f'| {g["dataset"]} | {g["regime"]} | CCN | {m["accuracy"]:.3f}% | {m["conditions"]} |')
        baseline_source=dict(path=str(baseline_path),sha256=sha(baseline_path),note='Previously completed audited benchmark; CCN readout is ablations/no_output_em, not historical primary.')
    lines+=['','## New native ablations and sensitivity','',
        '| Panel | Dataset | Order | Batch | Domain | Variant | Accuracy | Streams |','|---|---|---|---:|---|---|---:|---:|']
    for group,items in sorted(groups.items()):
        phase,ds,regime,b,domain,variant=group;value=float(np.mean([m['accuracy'] for _,m in items])*100)
        summary.append(dict(phase=phase,dataset=ds,regime=regime,batch_size=b,domain=domain,variant=variant,accuracy=value,streams=len(items)))
        lines.append(f'| {phase} | {ds} | {regime} | {b} | {domain} | {variant} | {value:.3f}% | {len(items)} |')
    contrasts=[];lines+=['','## Core paired differences from current CCN','','| Dataset | Order | Variant | Difference pp | 95% corruption interval |','|---|---|---|---:|---|']
    for ds in CFG['datasets']:
        for reg in CFG['core']['regimes']:
            selected=[r for r in rows if r['job']['phase']=='core' and r['job']['dataset']==ds and r['job']['regime']==reg and r['job']['corruption']!='clean']
            for variant in CFG['core']['variants']:
                by_c=collections.defaultdict(list)
                for r in selected:by_c[r['job']['corruption']].append(100*(r['metrics'][variant]['accuracy']-r['metrics']['reference_ccn']['accuracy']))
                if not by_c:continue
                vals=[np.mean(by_c[c]) for c in sorted(by_c)];ci=interval(vals)
                entry=dict(dataset=ds,regime=reg,variant=variant,difference_pp=float(np.mean(vals)),interval95=ci,corruptions=len(vals),streams=len(selected));contrasts.append(entry)
                lines.append(f'| {ds} | {reg} | {variant} | {entry["difference_pp"]:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |')
    diagnostic=[]
    for row in rows:
        if row['job']['phase']!='core':continue
        with np.load(row['raw_path']) as a:
            at=0
            for bi,b in enumerate(a['batch_sizes']):
                b=int(b);ys=a['labels'][at:at+b]
                diagnostic.append(dict(dataset=row['job']['dataset'],corruption=row['job']['corruption'],regime=row['job']['regime'],seed=row['job']['seed'],batch=bi,size=b,
                    prior_tv=float(np.abs(a['internal_priors'][bi]-a['true_priors'][bi]).sum()/2),
                    ccn_minus_hybrid_accuracy=float(np.mean(a['reference_ccn'][at:at+b]==ys)-np.mean(a['reference_hybrid'][at:at+b]==ys))))
                at+=b
    atomic(OUT/'prior_diagnostics.json',dict(note='Observational diagnostics; batches are not independent replicates.',rows=diagnostic))
    lines+=['','## Isolated native inference cost','','| Dataset | Method | Median ms/image | Images/second | Peak allocated MiB |','|---|---|---:|---:|---:|']
    for r in timings:lines.append(f'| {r["dataset"]} | {r["method"]} | {r["median_milliseconds_per_image"]:.4f} | {r["median_samples_per_second"]:.1f} | {r["peak_memory_bytes"]/1024**2:.1f} |')
    source_artifacts=[];lines+=['','## Source preparation reused','','| Dataset | Stored class-moment artifact bytes | Calibration |','|---|---:|---|']
    for ds in CFG['datasets']:
        path=ARCHIVE/f'outputs/research/results/prototypes_{ds}_resnet20.pt'
        entry=dict(dataset=ds,moment_file=str(path),moment_bytes=path.stat().st_size,sha256=sha(path),historical_preparation_time='Not measured here; reused, do not infer from inference timing')
        source_artifacts.append(entry);lines.append(f'| {ds} | {entry["moment_bytes"]} | Reuse 200 moment images/class and existing source-fitted temperature |')
    lines+=['','Source artifact size is serialized storage, not peak preparation memory. Historical source-preparation time is not remeasured or invented.','', '## Interpretation and scope','',
        'Core ablations: both datasets, all 15 corruption types at severity five, three stream seeds, shuffled/sorted, B64; clean is separate. Sensitivity: four prespecified corruption families, severity five, seed101. Reuse complete B64 CCN/shared-prior Hybrid/source controls from the core for the sensitivity endpoints. Do not present sensitivity means as full benchmark means.','',
        'Intervals resample corruption types after averaging seeds within type, conditional on the fixed pretrained checkpoint. They do not measure training-seed uncertainty and have no multiplicity correction. Clean and corruption outcomes, including regressions, are retained. Dirichlet ordering preserves exact global class counts; realized composition is saved per stream.','',
        'Timing uses a representative shuffled Gaussian-noise severity-five stream, excluding loading/source preparation/output EM and including native method updates. Suspended Tiny contexts consume memory but perform no computation. Accuracy-worker wall times are concurrent and are not latency estimates.','',
        'CIFAR has been inspected during development. These studies characterize the frozen method, not independent unseen-data confirmation. Tiny/ImageNet/audio remain paused. Extra backbones, oracle priors, aggregate feature diagnostics and continual recovery are deferred.','',
        'Reused complete five-severity benchmark evidence: ../ccn_final_output_v1/REPORT.md and the authoritative paper result mapping. Historical output-conditioned removals are not native ablations.']
    result=dict(complete=not missing and not missing_timing,fingerprint=identity,audited_bundles=len(rows),accuracy_variant_rows=sum(len(r['job']['variants']) for r in rows),
                reused_variant_rows=sum(len(r['reused_variants']) for r in rows),groups=summary,core_contrasts=contrasts,timing=timings,source_artifacts=source_artifacts,reused_benchmark=baseline_source,missing=missing,missing_timing=missing_timing,audited_utc=now())
    atomic(OUT/'aggregate.json',result);(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(audited=len(rows),missing=len(missing),timings=len(timings),complete=result['complete'])),flush=True)

if __name__=='__main__':main()
