"""Plot saved paired contrasts. No fitting, inference, reselection or new intervals."""
from pathlib import Path
import json,hashlib,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parents[1];E=R/'evidence'; A=R/'evidence';F=R/'figures/contribution';F.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.titleweight':'bold'})
colors={'shuffled':'#007f86','moderate':'#6572a7','class_sorted':'#b85a30'}
orders=['shuffled','moderate','class_sorted'];labels=['Shuffled','Moderate','Class-sorted']
paths=['comparison_audit.json','tiny_completed.json','cifar_focused_accuracy.json']
a=json.loads((E/paths[0]).read_text());t=json.loads((E/paths[1]).read_text());c=json.loads((E/paths[2]).read_text())
matched=[]
for x in a['attribution']:
 if x['comparison']=='native_correction':matched.append(dict(dataset=x['dataset'],regime=x['regime'],gain=x['delta'],low=x['ci95'][0],high=x['ci95'][1]))
for order in orders:
 x=t['paired_native_differences'][order]['matched_prior_hybrid'];matched.append(dict(dataset='tiny',regime=order,gain=x['delta_pp'],low=x['ci95_pp'][0],high=x['ci95_pp'][1]))
assert len(matched)==9 and all(0<x['low']<=x['gain']<=x['high'] for x in matched)
fig,axs=plt.subplots(1,3,figsize=(10.4,3.1),sharex=True,sharey=True)
fig.subplots_adjust(left=.12,right=.985,top=.78,bottom=.23,wspace=.15)
for ax,ds,title in zip(axs,['cifar10','cifar100','tiny'],['CIFAR-10-C','CIFAR-100-C','Tiny ImageNet-C']):
 ax.set_title(title,pad=14);ax.set_axisbelow(True);ax.grid(axis='x',alpha=.16);ax.axvline(0,color='#68757c',ls='--',lw=1)
 for i,o in enumerate(orders):
  x=next(x for x in matched if x['dataset']==ds and x['regime']==o);y=2-i
  ax.errorbar(x['gain'],y,xerr=[[x['gain']-x['low']],[x['high']-x['gain']]],fmt='o',color=colors[o],capsize=4,elinewidth=2,ms=7)
  ax.text(x['gain'],y+.23,f"+{x['gain']:.2f}",ha='center',va='bottom',fontsize=10,color=colors[o],fontweight='bold')
 ax.set_yticks([2,1,0],labels);ax.tick_params(axis='y',length=0);ax.set_xlim(-1,27);ax.set_ylim(-.45,2.65);ax.set_xticks([0,5,10,15,20,25])
fig.suptitle('Changing only the normalization rule',y=.99,fontsize=12)
fig.supxlabel('CCN minus Hybrid-TTN with identical estimated class proportions (percentage points)',y=.03,fontsize=10)
for ext in ['pdf','png','svg']:fig.savefig(F/f'matched_prior_gain.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
variants=['no_calibration','mean_prior','uniform_prior','hybrid_warmup','simple_mix']
vlabels=['No temperature calibration','Probability-average prior','Uniform prior','Hybrid-TTN preliminary\npredictor','Source/batch mix (0.5)']
contrasts=[]
for x in c['core_contrasts']:
 assert x['corruptions']==15 and x['streams']==45
 contrasts.append(dict(dataset=x['dataset'],regime=x['regime'],variant=x['variant'],gain=-x['difference_pp'],low=-x['interval95'][1],high=-x['interval95'][0]))
assert len(contrasts)==20 and all(x['low']<=x['gain']<=x['high'] for x in contrasts)
fig,axs=plt.subplots(1,2,figsize=(10.4,4.1),sharex=True,sharey=True)
fig.subplots_adjust(left=.25,right=.985,top=.79,bottom=.24,wspace=.13)
for ax,ds,title in zip(axs,['cifar10','cifar100'],['CIFAR-10-C','CIFAR-100-C']):
 ax.set_title(title,pad=11);ax.set_axisbelow(True);ax.grid(axis='x',alpha=.16);ax.axvspan(-10,0,color='#f4f1ef',zorder=0);ax.axvline(0,color='#68757c',ls='--',lw=1)
 for i,v in enumerate(variants):
  ax.axhline(4-i,color='#ededed',lw=.6,zorder=0)
  for o,offset,marker in [('shuffled',.13,'o'),('class_sorted',-.13,'s')]:
   x=next(x for x in contrasts if x['dataset']==ds and x['regime']==o and x['variant']==v)
   ax.errorbar(x['gain'],4-i+offset,xerr=[[x['gain']-x['low']],[x['high']-x['gain']]],fmt=marker,color=colors[o],capsize=3,elinewidth=1.7,ms=5)
 ax.set_yticks(range(4,-1,-1),vlabels);ax.tick_params(axis='y',length=0);ax.set_xlim(-10,50);ax.set_ylim(-.5,4.6);ax.set_xticks([-10,0,10,20,30,40,50])
fig.suptitle('Component replacements: gains and trade-offs',y=.99,fontsize=13)
fig.legend(handles=[Line2D([0],[0],color=colors[o],marker=m,lw=1.5,label=l) for o,m,l in [('shuffled','o','Shuffled'),('class_sorted','s','Class-sorted')]],loc='upper center',bbox_to_anchor=(.62,.93),ncol=2,frameon=False)
fig.supxlabel('CCN − variant accuracy (percentage points)',x=.62,y=.08,fontsize=11)
fig.text(.62,.015,'Negative: variant better   |   Positive: CCN better   ·   Paired 95% intervals',ha='center',fontsize=9,color='#475860')
for ext in ['pdf','png','svg']:fig.savefig(F/f'component_replacement_gain.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
(A/'contribution_plot_data.json').write_text(json.dumps(dict(matched_prior=matched,component_replacements=contrasts,uncertainty='Saved paired 95% bootstrap intervals over 15 corruption families; conditional on fixed source checkpoints',matched_scope='15 corruptions x5 severities x3 ordering seeds',component_scope='15 corruptions x severity5 x3 ordering seeds',source_sha256={p:hashlib.sha256((E/p).read_bytes()).hexdigest() for p in paths}),indent=2))
for name,rows in [('matched_prior_plot_values.csv',matched),('component_replacement_plot_values.csv',contrasts)]:
 with (A/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print('Saved two figures, 9 matched-prior and 20 component contrasts with existing intervals.')
