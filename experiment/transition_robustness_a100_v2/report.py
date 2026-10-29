"""Audit every raw sequence, preserve failures, report paired recovery curves."""
import argparse,collections
from .common import *

def windows(pred,truth,other):
    size=CFG['metrics']['recovery_window_batches']*64
    result=[]
    for lo in range(0,len(truth),size):
        hi=min(lo+size,len(truth));a=float(np.mean(pred[lo:hi]==truth[lo:hi]));b=float(np.mean(other[lo:hi]==truth[lo:hi]))
        result.append(dict(start_sample=lo,end_sample=hi,accuracy=a,reset_accuracy=b,gap_pp=100*(a-b),full_window=hi-lo==size))
    return result
def recovery(ws):
    n=CFG['metrics']['recovery_consecutive_windows'];tol=CFG['metrics']['recovery_tolerance_pp']
    for i in range(n-1,len(ws)):
        if all(w['full_window'] and w['gap_pp']>=-tol for w in ws[i-n+1:i+1]):
            return dict(recovered=True,samples=ws[i]['end_sample'],batches=ws[i]['end_sample']//64)
    return dict(recovered=False,samples=None,batches=None)
def main(require_complete=False):
    identity=fingerprint();js=jobs();present=[j for j in js if (OUT/'conditions'/key(j)/'summary.json').exists()]
    if require_complete:assert len(present)==len(js)==120
    rows=[];series=[]
    for j in present:
        m=verify(j,identity);names=BUNDLE if j['group']=='ccn_bundle' else [j['group']]
        with np.load(OUT/'conditions'/key(j)/'predictions.npz') as z:
            for si,c in enumerate(segments(j['direction'])):
                a,_=control(j['dataset'],c,j['regime'],j['seed']);truth=a['labels'];batches=[slice(t,min(t+64,len(truth))) for t in range(0,len(truth),64)]
                for method in names:
                    pred=z[method][si];ref=a[method];ws=windows(pred,truth,ref)
                    row={k:v for k,v in j.items() if k!='group'}
                    row.update(method=method,segment=si,corruption=c,accuracy=float(np.mean(pred==truth)),reset_accuracy=float(np.mean(ref==truth)),early_accuracy=float(np.mean(pred[:640]==truth[:640])),early_reset_accuracy=float(np.mean(ref[:640]==truth[:640])),late_accuracy=float(np.mean(pred[batches[-10].start:]==truth[batches[-10].start:])),late_reset_accuracy=float(np.mean(ref[batches[-10].start:]==truth[batches[-10].start:])),recovery=recovery(ws))
                    row['gap_pp']=100*(row['accuracy']-row['reset_accuracy']);rows.append(row);series.append(dict(**row,windows=ws))
    # Stateless source/current-batch/TTN/Hybrid do not change across domain history.
    seen={(j['dataset'],j['regime'],j['seed'],j['direction']) for j in present if j['group']=='ccn_bundle'}
    for ds,r,s,direction in sorted(seen):
        for si,c in enumerate(segments(direction)):
            a,m=control(ds,c,r,s)
            for method in STATELESS:
                rows.append(dict(dataset=ds,regime=r,seed=s,direction=direction,method=method,segment=si,corruption=c,accuracy=m['accuracy'][method],reset_accuracy=m['accuracy'][method],gap_pp=0.0,reused_stateless=True))
    groups=collections.defaultdict(list)
    for r in rows:groups[(r['dataset'],r['regime'],r['method'])].append(r)
    summary=[]
    for (ds,reg,method),rs in sorted(groups.items()):
        corrupt=[r for r in rs if r['corruption']!='clean'];initial=[r for r in rs if r['segment']==0];final=[r for r in rs if r['segment']==5]
        summary.append(dict(dataset=ds,regime=reg,method=method,sequences=len(final),corruption_accuracy=100*float(np.mean([r['accuracy'] for r in corrupt])),reset_corruption_accuracy=100*float(np.mean([r['reset_accuracy'] for r in corrupt])),corruption_gap_pp=float(np.mean([r['gap_pp'] for r in corrupt])),initial_clean_accuracy=100*float(np.mean([r['accuracy'] for r in initial])),return_clean_accuracy=100*float(np.mean([r['accuracy'] for r in final])),return_clean_gap_pp=float(np.mean([r['gap_pp'] for r in final])),return_gap_range_pp=[min(r['gap_pp'] for r in final),max(r['gap_pp'] for r in final)],not_recovered=sum(not r['recovery']['recovered'] for r in final if 'recovery' in r)))
    result=dict(study=CFG['study'],complete=len(present)==120,full_raw_audit=True,fingerprint=identity,completed_jobs=len(present),total_jobs=120,summary=summary,rows=rows,trajectories=series,protocol=CFG,validation_amendment=lock(),created_utc=now())
    atomic(OUT/'aggregate.json',result)
    lines=['# Continual transition and clean-recovery diagnostic','',f'Audited sequence jobs: {len(present)}/120. Two datasets, two stream regimes, three seeds, two corruption directions. Four corruption families at severity five; 9,000 repeated identities per segment.','',
    'No-reset minus fresh-reset contrasts measure history effects conditional on each method, not an oracle bound. Native predictions only. TENT/EATA/TRIBE reset controls use versioned same-A100 references under the documented validation amendment; other reset controls and stateless methods reuse audited saved raw predictions. The first clean segment must replay exactly.','',
    '| Dataset | Order | Method | Corrupt acc. | Reset acc. | Difference pp | Return-clean acc. | Return-clean gap pp | Not recovered / sequences |','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['dataset']} | {r['regime']} | {r['method']} | {r['corruption_accuracy']:.2f} | {r['reset_corruption_accuracy']:.2f} | {r['corruption_gap_pp']:+.2f} | {r['return_clean_accuracy']:.2f} | {r['return_clean_gap_pp']:+.2f} | {r['not_recovered']}/{r['sequences']} |")
    lines+=['','Recovery: three consecutive nonoverlapping 10-batch windows within 1pp of, or better than, the matched reset control. A descriptive criterion, not statistical equivalence. Stateless controls have zero history gap by construction.','', 'Limitations: '+ '; '.join(CFG['limitations'])+'.','', 'All seeds/directions and negative outcomes retained. This diagnostic does not establish performance over arbitrary continual streams. No source preparation or isolated efficiency measurements are repeated.']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    if present:plot(series)
    print('REPORT',len(present),flush=True)
def plot(series):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for direction in CFG['directions']:
        fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
        for di,ds in enumerate(CFG['datasets']):
            for ri,reg in enumerate(CFG['regimes']):
                ax=axes[di,ri]
                for method in ['ccn','matched_hybrid','balanced_bn','tribe','eata','tent']:
                    vals=collections.defaultdict(list);reset=collections.defaultdict(list)
                    for r in series:
                        if (r['dataset'],r['regime'],r['direction'],r['method'])!=(ds,reg,direction,method):continue
                        for i,w in enumerate(r['windows']):
                            x=r['segment']*9000+(w['start_sample']+w['end_sample'])/2
                            vals[x].append(100*w['accuracy']);reset[x].append(100*w['reset_accuracy'])
                    if vals:
                        xx=sorted(vals);ax.plot(xx,[np.mean(vals[x]) for x in xx],label=method,lw=1.3)
                        if method=='ccn':ax.plot(xx,[np.mean(reset[x]) for x in xx],'k--',label='CCN fresh reset',lw=1)
                for t in range(1,6):ax.axvline(t*9000,color='gray',lw=.5)
                ax.set_title(ds+' / '+reg);ax.set_ylim(0,100);ax.set_ylabel('Accuracy (%)');ax.grid(alpha=.15)
                ax.set_xticks(np.arange(6)*9000+4500,segments(direction),rotation=20,fontsize=7)
        axes[0,0].legend(fontsize=7,ncol=2);fig.suptitle('No-reset transitions: '+direction+' order; window means over 3 stream seeds')
        fig.tight_layout();fig.savefig(OUT/f'trajectory_{direction}.png',dpi=160);fig.savefig(OUT/f'trajectory_{direction}.pdf');plt.close(fig)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--require-complete',action='store_true');a=ap.parse_args();main(a.require_complete)
