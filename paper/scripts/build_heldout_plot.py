"""Render the held-out-class diagnostic from unchanged saved corruption-type values."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parents[1]
E = P/'evidence/v2'
F = P/'figures/v2'
fam = pd.read_csv(E/'heldout_affine_families.csv')
summary = pd.read_csv(E/'heldout_affine_summary.csv')
TEAL,ORANGE,GRAY = '#006c72','#b2552e','#5b6372'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                    'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
layers=['bn1','layer2.1.bn1','layer3.2.bn2']
R=np.random.default_rng(20261103).integers(15,size=(20000,15))
fig,axs=plt.subplots(2,2,figsize=(7.15,3.65),layout='constrained',sharex=True)
checked=0
for j,ds in enumerate(['cifar10','cifar100']):
    for i,metric in enumerate(['mean_error','sd_error']):
        ax=axs[i,j];ax.grid(axis='y',alpha=.2)
        for side,(method,color) in enumerate([('unchanged',GRAY),('estimated',TEAL),('oracle',ORANGE)]):
            for k,layer in enumerate(layers):
                sub=fam[(fam.dataset==ds)&(fam.layer==layer)].pivot(index='corruption',columns='method',values=metric)
                y=sub[method].to_numpy();delta=(sub['unchanged']-sub[method]).to_numpy()
                ci=np.quantile(y[R].mean(1),[.025,.975]);dc=np.quantile(delta[R].mean(1),[.025,.975]);mid=y.mean()
                saved=summary[(summary.dataset==ds)&(summary.layer==layer)&(summary.metric==metric)&(summary.method==method)].iloc[0]
                assert np.allclose([mid,*ci,delta.mean(),*dc],saved[['error','low','high','error_reduction','delta_low','delta_high']].astype(float),rtol=0,atol=1e-12)
                checked+=1;loc=k+(side-1)*.22
                ax.scatter(loc+np.linspace(-.055,.055,len(y)),y,s=5,alpha=.28,color=color,edgecolors='none')
                ax.errorbar(loc,mid,yerr=[[mid-ci[0]],[ci[1]-mid]],fmt='o',ms=4,capsize=2,color=color)
        if i==0:ax.set_title(['CIFAR-10-C','CIFAR-100-C'][j])
        if j==0:ax.set_ylabel(['Feature-mean error','Standard-deviation error'][i]+'\n(source SD units)',fontsize=8.5)
        ax.set_ylim(bottom=0);ax.set_xticks(range(3),['Early','Middle','Late'])
fig.legend([Line2D([],[],color=c,marker='o',linestyle='none') for c in [GRAY,TEAL,ORANGE]],
           ['Unchanged clean','Estimated class proportions','True class proportions (diagnostic)'],
           loc='outside lower center',ncol=3,frameon=False,fontsize=8)
for ext in ['pdf','png']:
    fig.savefig(F/('heldout_affine.'+ext),dpi=180,bbox_inches='tight',pad_inches=.05)
plt.close(fig)
print(f'Rendered held-out plot: all {checked} means and intervals match saved values.')
