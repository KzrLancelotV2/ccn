"""CPU-only figures from audited new diagnostics, once queues have completed."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *

def render(result):
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','svg.fonttype':'none'})
    def save(fig,name):
        fig.savefig(dest/(name+'.svg'),bbox_inches='tight');fig.savefig(dest/(name+'.png'),dpi=170,bbox_inches='tight');plt.close(fig)
    colors={'ccn':'#007c83','matched_hybrid':'#b55a30','balanced_bn':'#6c6ea0','source':'#777777','tent':'#a08a17','tribe':'#b14b7d','note':'#4173aa'}
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for di,ds in enumerate(CFG['datasets']):
        for ci,c in enumerate(CFG['corruptions']):
            ax=axes[di,ci]
            for method,color in colors.items():
                rs=[r for r in result['records'] if r['dataset']==ds and r['corruption']==c and r['method']==method]
                curve=[]
                for phase in range(3):
                    rr=[r for r in rs if r['phase']==phase];assert len(rr)==3
                    curve.extend([100*np.mean([r['windows'][w]['continuous']-r['windows'][w]['reset'] for r in rr]) for w in range(7)])
                ax.plot(np.arange(21)*5+5,curve,label=method,color=color,lw=1.5)
            for b in [35,70]:ax.axvline(b,color='#777777',lw=.7,ls=':')
            ax.axhline(0,color='#aaaaaa',lw=.7);ax.set_title(ds+' / '+c);ax.set_xlabel('Batch index; switches after35 and70');ax.set_ylabel('Continuous minus reset accuracy (pp)');ax.grid(alpha=.2)
    axes[0,0].legend(ncol=2,fontsize=8)
    fig.suptitle('Class-prior transitions:80/20 →20/80 →80/20; mean of3 stream seeds')
    save(fig,'prior_transition_context_gap')
    parent=ROOT/'results/paper_completion_v1';done=json.loads((parent/'COMPLETE.json').read_text());assert done['aggregate_sha256']==sha(parent/'aggregate.json')
    a=json.loads((parent/'aggregate.json').read_text());assert a['complete']
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for ax,ds in zip(axes,CFG['datasets']):
        for reg,color in [('shuffled','#007c83'),('class_sorted','#b55a30')]:
            rs=sorted([r for r in a['moment_budget'] if r['dataset']==ds and r['regime']==reg],key=lambda r:r['moment_examples_per_class'])
            xs=[r['moment_examples_per_class'] for r in rs];ys=[100*r['accuracy'] for r in rs]
            ref=next(r for r in a['panels'] if r['phase']=='moment_budget' and r['dataset']==ds and r['regime']==reg and r['variant']=='reference_ccn')
            ax.plot(xs+[200],ys+[100*ref['accuracy']],'-o',color=color,label=reg)
            for r in rs:ax.scatter([r['moment_examples_per_class']]*3,[100*v for v in r['per_subset_seed'].values()],color=color,s=14,alpha=.5)
        ax.set_title(ds);ax.set_xlabel('Source moment examples/class');ax.set_ylabel('Native accuracy (%)');ax.set_xticks([20,50,100,200]);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Moment-budget sensitivity; dots:3 subset seeds;200/class:original saved pool')
    save(fig,'source_moment_budget')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    variants=['reference_ccn','mean_correction_only','variance_correction_only']
    for ax,ds in zip(axes,CFG['datasets']):
        for i,(reg,color) in enumerate([('shuffled','#007c83'),('class_sorted','#b55a30')]):
            values=[100*next(r for r in a['panels'] if r['phase']=='decomposition' and r['dataset']==ds and r['regime']==reg and r['domain']=='corrupted' and r['variant']==v)['accuracy'] for v in variants]
            ax.bar(np.arange(3)+(i-.5)*.35,values,width=.35,label=reg,color=color)
        ax.set_xticks(range(3),['Full CCN','Mean only','Variance only']);ax.set_ylim(0,100);ax.set_ylabel('Native accuracy (%)');ax.set_title(ds);ax.legend()
    fig.suptitle('Normalization-moment removals:15 corruptions,severity5,3 order seeds')
    save(fig,'normalization_moment_components')
    atomic(dest/'provenance.json',dict(prior_aggregate_sha256=sha(OUT/'aggregate.json'),completion_aggregate_sha256=sha(parent/'aggregate.json'),scope='Descriptive curves; no independent-image confidence intervals; all losses retained.'))
