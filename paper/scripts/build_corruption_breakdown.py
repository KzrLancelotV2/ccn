"""Build the native CIFAR corruption breakdown from saved evidence; no inference."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parents[1]
E = PAPER / 'evidence'
AUDIT = PAPER / 'evidence'
AUDIT.mkdir(exist_ok=True)
OUT = PAPER / 'figures'
SOURCES = [E / 'cifar_native_per_condition.csv', E / 'note_paper_v1/per_condition.csv',
           E / 'recent_baselines_v1/per_condition.csv', E / 'unitta_v1/per_condition.csv', E / 'dart_repaired_v2/per_condition.csv']
METHODS = dict(source='Source', batch_bn='Batch BN', ttn='TTN', hybrid_ttn='Hybrid-TTN',
               balanced_bn='Balanced BN', unmix_tns='UnMix-TNS', tent='TENT', eata='EATA',
               tribe='TRIBE', note='NOTE', latta='TENT+LATTA', unitta='UniTTA', dart='DART')
CORRUPTIONS = ['gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur',
               'motion_blur','zoom_blur','snow','frost','fog','brightness','contrast',
               'elastic_transform','pixelate','jpeg_compression']
SHORT = ['Gaussian','Shot','Impulse','Defocus','Glass','Motion','Zoom','Snow','Frost',
         'Fog','Brightness','Contrast','Elastic','Pixelate','JPEG']
DATASETS = dict(cifar10='CIFAR-10-C', cifar100='CIFAR-100-C')
ORDERS = dict(shuffled='Shuffled', class_sorted='Class-sorted')
for name in ['note_paper_v1', 'recent_baselines_v1', 'unitta_v1']:
    audit = json.loads((E/name/'aggregate.json').read_text())
    assert audit['complete'] and audit['full_raw_audit'], name
dart_dir = E/'dart_repaired_v2'
dart_scope = json.loads((dart_dir/'figure_scope.json').read_text())
assert hashlib.sha256((dart_dir/'per_condition.csv').read_bytes()).hexdigest() == dart_scope['csv_sha256']
unavailable = {(ds, 'dart') for ds in DATASETS if ds+'_resnet20' not in dart_scope['audited_main_profiles']}

records = defaultdict(dict)
for path in SOURCES:
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            ds = row.get('dataset') or row['profile'].split('_')[0]
            if ds not in DATASETS or row['regime'] not in ORDERS or row['corruption'] not in CORRUPTIONS:
                continue
            if 'phase' in row and (row['phase'] != 'main' or row['profile'] != ds+'_resnet20'):
                continue
            method = row['method']
            if method not in METHODS and method != 'ccn_current_native':
                continue
            key = ds, row['regime'], method, row['corruption']
            condition = int(row['severity']), int(row['seed'])
            assert condition not in records[key], (key, condition)
            records[key][condition] = (float(row['accuracy']), row['stream_sha256'])

expected = {(severity, seed) for severity in range(1,6) for seed in [101,202,303]}
data = []
matrices = {}
for ds in DATASETS:
    for order in ORDERS:
        values = []
        for method in METHODS:
            if (ds, method) in unavailable:
                assert not any(records[ds,order,method,c] for c in CORRUPTIONS)
                values.append([np.nan]*len(CORRUPTIONS))
                continue
            line = []
            for corruption in CORRUPTIONS:
                a = records[ds,order,'ccn_current_native',corruption]
                b = records[ds,order,method,corruption]
                assert set(a) == set(b) == expected
                assert all(a[k][1] == b[k][1] for k in expected), (ds,order,method,corruption)
                ccn = 100*np.mean([a[k][0] for k in sorted(expected)])
                baseline = 100*np.mean([b[k][0] for k in sorted(expected)])
                delta = ccn-baseline
                line.append(delta)
                data.append(dict(dataset=ds,order=order,baseline=method,corruption=corruption,
                                 ccn_accuracy=ccn,baseline_accuracy=baseline,delta_pp=delta,conditions=15))
            values.append(line)
        matrices[ds,order] = np.array(values)

# Reproduce every plotted method's published aggregate to its two-decimal precision.
table = (PAPER/'concise/benchmark_full.tex').read_text()
validations = []
for method,label in list(METHODS.items()) + [('ccn_current_native',r'\ccn')]:
    line = next(x for x in table.splitlines() if x.startswith(label+' &') or x.startswith(label+'$'))
    cells = line.split(' & ')[1:]
    for di,ds in enumerate(DATASETS):
        for order,oi in [('shuffled',0),('class_sorted',2)]:
            if (ds, method) in unavailable:
                assert cells[di*3+oi].strip().startswith('--')
                continue
            published = float(re.search(r'\d+\.\d+',cells[di*3+oi]).group())
            mean = 100*np.mean([v[0] for c in CORRUPTIONS for v in records[ds,order,method,c].values()])
            assert abs(mean-published) <= .0051, (ds,order,method,mean,published)
            validations.append(dict(dataset=ds,order=order,method=method,mean=mean,published=published))

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axes = plt.subplots(2,2,figsize=(10.2,7.7),layout='constrained')
for ax,(ds,order) in zip(axes.ravel(),matrices):
    values = matrices[ds,order]
    im=ax.imshow(values,aspect='auto',cmap=plt.get_cmap('RdBu').with_extremes(bad='#d8d8d8'),vmin=-20,vmax=20,interpolation='nearest')
    ax.set_title(DATASETS[ds]+' / '+ORDERS[order],fontsize=11,pad=10)
    ax.set_xticks(range(15),SHORT,rotation=60,ha='right',fontsize=8)
    ax.set_yticks(range(len(METHODS)),list(METHODS.values()),fontsize=9)
    ax.set_xticks(np.arange(-.5,15,1),minor=True)
    ax.set_yticks(np.arange(-.5,len(METHODS),1),minor=True)
    ax.grid(which='minor',color='white',lw=.3,alpha=.6)
    ax.tick_params(which='both',length=0)
    for boundary in [2.5,6.5,10.5]:
        ax.axvline(boundary,color='#444444',lw=.6)
    for spine in ax.spines.values():
        spine.set_visible(False)
bar=fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.8,pad=.025,aspect=35,extend='both')
bar.set_label('CCN minus baseline accuracy (percentage points)')
for suffix in ['pdf','svg','png']:
    fig.savefig(OUT/('corruption_breakdown.'+suffix),dpi=200,bbox_inches='tight')
plt.close(fig)
with (AUDIT/'corruption_breakdown.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
summary=[]
for (ds,order),a in matrices.items():
    for method,row in zip(METHODS,a):
        if (ds, method) in unavailable:
            continue
        summary.append(dict(dataset=ds,order=order,baseline=method,wins=int((row>0).sum()),
                            losses=int((row<0).sum()),mean_delta_pp=float(row.mean())))
report=dict(no_new_inference=True,conditions_per_cell=15,comparisons=len(data),
            source_sha256={str(p.relative_to(PAPER.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES},
            all_stream_hashes_match=True,main_table_checks=validations,summary=summary,
            color_limits=[-20,20],uncapped_values='evidence/corruption_breakdown.csv')
(AUDIT/'corruption_breakdown_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'comparisons':len(data),'main_table_checks':len(validations),
                  'selected_summary':[x for x in summary if x['baseline'] in ['ttn','note','unitta']]},indent=2))
