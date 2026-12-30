"""Compact main-paper view of saved diagnostics; full layer panels remain in supplement.

Display choice (2026-11-15): final BN, both datasets, original-source versus
estimated-mixture reference. No pooling across datasets or selection of probes.
Original uniform/oracle controls and all layers are retained in the supplement.
"""
from pathlib import Path
import hashlib, json, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PAPER = Path(__file__).resolve().parents[1]
DATA = PAPER/'evidence/composition_mechanism'
OUT = PAPER/'figures/composition_mechanism'
OUT.mkdir(exist_ok=True)
source = DATA/'plot_values.csv'
s = pd.read_csv(source)
units = pd.read_csv(DATA/'unit_values.csv')
layers = json.loads((DATA/'protocol.json').read_text())['layers']
layer = layers[-1]
levels = ['balanced','quarter','half','three_quarters','pure']
panels = [('clean','false_update'),('corrupted','paired_transfer_error')]
methods = ['source_bn','ccn_estimated']
datasets = ['cifar10','cifar100']
shown = s[(s.layer==layer) & s.method.isin(methods) &
          (((s.scope=='clean') & (s.metric=='false_update')) |
           ((s.scope=='corrupted') & (s.metric=='paired_transfer_error')))].copy()
assert len(shown)==40
# Verify every displayed value/interval from the same bootstrap units, without inference.
for row in shown.itertuples():
    u=units[(units.dataset==row.dataset)&(units.scope==row.scope)&
            (units.layer==row.layer)&(units.level==row.level)&
            (units.method==row.method)&(units.metric==row.metric)].value.to_numpy()
    assert len(u)==row.independent_units
    assert np.isclose(u.mean(),row.mean,atol=1e-12)
    rng=np.random.default_rng(20261111)
    lo,hi=np.percentile(u[rng.integers(len(u),size=(20000,len(u)))].mean(1),[2.5,97.5])
    assert np.allclose([lo,hi],[row.low,row.high],atol=1e-12)
shown.to_csv(OUT/'compact_plot_values.csv',index=False)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
 'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
colors={'source_bn':'#b65a32','ccn_estimated':'#007f86'}
styles={'cifar10':('-', 'o'),'cifar100':('--', 's')}
fig,axs=plt.subplots(1,2,figsize=(7.05,3.55))
for ax,(scope,metric) in zip(axs,panels):
    for ds in datasets:
        for method in methods:
            v=shown[(shown.dataset==ds)&(shown.scope==scope)&(shown.method==method)].set_index('level').loc[levels]
            x=v.dominant.to_numpy()*100
            ls,marker=styles[ds]
            ax.fill_between(x,v.low,v.high,color=colors[method],alpha=.10,lw=0)
            ax.plot(x,v['mean'],ls=ls,marker=marker,ms=3.7,lw=1.7,color=colors[method])
    ax.set(xlim=(0,104),ylim=(0,.43 if scope=='clean' else .75),xticks=[0,25,50,75,100])
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    ax.set_xlabel('Largest class share in the batch (%)',fontsize=8.6)
    ax.set_ylabel('BN moment change (normalized)' if scope=='clean' else 'Transferred-moment error (normalized)',fontsize=9)
axs[0].set_title('(a) Clean inputs\nAvoid unnecessary correction',loc='left',fontsize=10,fontweight='bold',pad=9)
axs[1].set_title('(b) Corrupted inputs\nEstimate corruption more accurately',loc='left',fontsize=10,fontweight='bold',pad=9)
axs[0].text(.04,.93,'Lower is better; zero = unchanged',transform=axs[0].transAxes,fontsize=7.8,color='#47555a',va='top')
axs[1].text(.04,.93,'Lower is better; paired-image reference',transform=axs[1].transAxes,fontsize=7.8,color='#47555a',va='top')
handles=[Line2D([],[],color=colors[m],ls=styles[ds][0],marker=styles[ds][1],lw=1.7,ms=3.7,
                label=('Overall source reference' if m=='source_bn' else 'CCN')+' / '+('CIFAR-10' if ds=='cifar10' else 'CIFAR-100'))
         for m in methods for ds in datasets]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.002),ncol=2,frameon=False,fontsize=8.5,columnspacing=2.8)
fig.subplots_adjust(left=.095,right=.985,bottom=.29,top=.79,wspace=.34)
for ext in ['pdf','png','svg']:
    fig.savefig(OUT/f'composition_compact.{ext}',dpi=220,facecolor='white',bbox_inches='tight',pad_inches=.04)
plt.close(fig)
provenance={'new_inference_runs':0,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
 'layer':layer,'display_selection':'Final BN in both datasets for readability; all layers and four references retained in supplement.',
 'displayed_values_and_intervals_recomputed':40,'bootstrap_draws':20000,'bootstrap_seed':20261111,
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(shown[shown.level=='pure'][['dataset','scope','method','mean']].to_string(index=False))
