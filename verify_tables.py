"""Check the printed appendix tables against the archived numerical results."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
E = ROOT / "paper/evidence"
TEX = ROOT / "paper/concise"
DATASETS = ("cifar10", "cifar100")
ORDERS = ("shuffled", "class_sorted")
PROFILES = ("cifar10_resnet20", "cifar100_resnet20", "tiny_resnet18")
ALL_ORDERS = ("shuffled", "moderate", "class_sorted")
sources = {m: json.loads((E / directory / "aggregate.json").read_text())
           for m, directory in {"dart":"dart_repaired_v2","unitta":"unitta_v1","latta":"recent_baselines_v1","note":"note_paper_v1"}.items()}
names = dict(zip(["Source","Batch BN","TTN","Hybrid-TTN","Balanced BN","UnMix-TNS","TENT","TENT+LATTA","EATA","TRIBE","NOTE","UniTTA","DART","CCN","Matched-prior Hybrid-TTN","Preliminary"],
                 ["source","batch_bn","ttn","hybrid_ttn","balanced_bn","unmix_tns","tent","latta","eata","tribe","note","unitta","dart","ccn","matched_hybrid","warmup_only"]))
def table(file,label):
    text=(TEX/file).read_text().split(r'\label{tab:'+label+'}',1)[1].split(r'\end{tabular}',1)[0]
    text=text.replace(r'\shortstack[l]{Matched-prior\\Hybrid-TTN}','Matched-prior Hybrid-TTN').replace(r'\ccn','CCN').replace(r'EATA$^\dagger$','EATA')
    for line in text.splitlines():
        if '&' not in line: continue
        cells=line.replace(r'\midrule','').split('&')
        if not re.search(r'\d+\.\d+',cells[-1]):continue
        yield [c.strip() for c in cells]
total=0
def check(cells,expected):
    global total
    actual=[float(v) for c in cells for v in re.findall(r'-?\d+\.\d+',c)]
    np.testing.assert_allclose(actual,expected,rtol=0,atol=.005000001,err_msg=str(cells))
    total+=len(actual)
def score(profile,order,m):
    if m in sources:
        return 100*next(x['accuracy'] for x in sources[m]['panels'] if x['method']==m and x['profile']==profile and x['regime']==order and x['phase']=='main' and x['domain']=='corrupted')
    alias={'matched_hybrid':'matched_prior_hybrid'}.get(m,m)
    return 100*next(x['baseline_accuracy'] for x in sources['dart']['comparisons'] if x['profile']==profile and x['regime']==order and x['domain']=='corrupted' and x['baseline']==('ccn_current_native' if alias=='ccn' and profile.endswith('_resnet20') else alias))
for file,label in [('benchmark_full.tex','benchmark-full'),('benchmark.tex','benchmark'),('additional.tex','vgg-compact')]:
    for name,*cells in table(file,label):
        profiles,orders=(('cifar10_vgg16_bn',),ORDERS) if label=='vgg-compact' else (PROFILES,ALL_ORDERS)
        check(cells,[score(p,o,names[name]) for p in profiles for o in orders])
matched=pd.read_csv(E/'matched_prior_plot_values.csv')
for cells in table('matched_prior_table.tex','matched'):
    if cells[0]:ds={'CIFAR-10-C':'cifar10','CIFAR-100-C':'cifar100','Tiny ImageNet-C':'tiny'}[cells[0]]
    row=matched.query('dataset==@ds and regime==@o',local_dict={'o':dict(zip(('Shuffled','Moderate imbalance','Class-sorted'),ALL_ORDERS))[cells[1]],'ds':ds}).iloc[0]
    check(cells[2:],row[['gain','low','high']].astype(float))
groups=pd.read_csv(E/'focused_values.csv').query("domain=='corruptions'")
def focused(phase,ds,o,m,b=64):
    return groups.query('phase==@phase and dataset==@ds and regime==@o and batch_size==@b and variant==@m').accuracy.item()
for row,m in zip(table('ablations.tex','ablations'),['reference_ccn','reference_hybrid','no_calibration','mean_prior','uniform_prior','hybrid_warmup','simple_mix'],strict=True):
    check(row[1:],[focused('core',d,o,m) for d in DATASETS for o in ORDERS])
for val,name,*cells in table('additional.tex','batch-compact'):
    if val:b=int(val)
    check(cells,[focused('sensitivity_reference' if b==64 else 'batch',d,o,names[name],b) for d in DATASETS for o in ORDERS])
for val,name,*cells in table('additional.tex','correlation-compact'):
    if val:o='dirichlet_'+val
    m=names[name]
    check(cells,[100*next(x['accuracy'] for x in sources[m]['panels'] if x['method']==m and x['phase']=='correlation' and x['profile']==d+'_resnet20' and x['regime']==o) if m in sources else focused('correlation',d,o,m) for d in DATASETS])
budget=pd.read_csv(E/'moment_budget.csv')
for n,*cells in table('additional.tex','budget-compact'):
    sub=budget[budget.variant.eq('reference_ccn') if n=='200' else budget.variant.str.startswith('n'+n+'_')]
    check(cells,[100*sub.query('dataset==@d and regime==@o').accuracy.mean() for d in DATASETS for o in ORDERS])
prior=pd.read_csv(E/'prior_transition.csv')
transition=pd.read_csv(E/'transition_segment_metrics.csv')
for name,*cells in table('additional.tex','transition-compact'):
    m=names[name]
    if m in sources:
        sub=pd.DataFrame([x for x in sources[m]['transition_rows'] if x['method']==m and x['phase']=='transition' and 1<=x['segment']<=4]);sub['dataset']=sub.profile.str.split('_').str[0]
    else:sub=transition.query('method==@m and 1<=segment<=4')
    check(cells,[100*sub.query('dataset==@d and regime==@o').accuracy.mean() for d in DATASETS for o in ORDERS])
for name,*cells in table('additional.tex','prior-compact'):
    m=names[name]
    if m in ('latta','unitta','dart'):
        sub=pd.DataFrame([x for x in sources[m]['transition_rows'] if x['method']==m and x['phase']=='prior_transition']);sub['dataset']=sub.profile.str.split('_').str[0]
    else:sub=prior.query('method==@m').rename(columns={'phase':'segment','continuous_accuracy':'accuracy'})
    check(cells,[100*sub.query('dataset==@d and segment==@i').accuracy.mean() for d in DATASETS for i in range(3)])
for name,*cells in table('recent_cost.tex','recent-cost'):
    m=names[name]; values=[]
    for d in DATASETS:
        obs=sources[m]['timing'][m+'__'+d+'_resnet20']['measurements']
        values.extend([round(float(np.median([x['ms_per_image'] for x in obs])),3),round(max(x['peak_memory_bytes'] for x in obs)/2**20,1)])
    check(cells,values)
features=pd.read_csv(E/'feature_records.csv')
assert len(features)==288 and (features.ccn_distance<features.corrupted_source_distance).sum()==264
print(f'Checked {total} printed values and 288 feature records.')


