"""Descriptive saved-prior analysis and prespecified, identity-paired feature subset."""
import argparse,csv,json
from collections import defaultdict
import numpy as np
import torch
from scipy.stats import spearmanr
from .common import *
install_cifar()
from core import obtain_predictor,clean_data,corrupt_data,tensor_images
from cifar_focused_v1.common import matrix as focused_matrix,key as focused_key,verify as focused_verify,OUT as FOCUSED

def focused(j):
    job=next(k for k in focused_matrix() if k['phase']=='core' and all(k[n]==j[n] for n in ['dataset','corruption','severity','regime','seed']))
    path=FOCUSED/'conditions'/focused_key(job)/'summary.json';r=focused_verify(path)
    with np.load(r['raw_path'],allow_pickle=False) as z:a={n:z[n].copy() for n in z.files}
    return r,a

def corr(x,y):
    return float(spearmanr(x,y).statistic) if np.ptp(x)>0 and np.ptp(y)>0 else None

def prior_analysis():
    fp=identity();records=[];provenance=[]
    for j in focused_matrix():
        if j['phase']!='core' or j['corruption']=='clean':continue
        r,a=focused(j);provenance.append(dict(job=j,raw_sha256=r['raw_sha256'],raw_path=r['raw_path']))
        at=0
        for bi,n in enumerate(a['batch_sizes']):
            n=int(n);y=a['labels'][at:at+n];q=a['internal_priors'][bi];true=np.bincount(y,minlength=len(q))/n
            np.testing.assert_allclose(true,a['true_priors'][bi],atol=1e-7,rtol=0)
            c=float((a['reference_ccn'][at:at+n]==y).mean());h=float((a['reference_hybrid'][at:at+n]==y).mean())
            records.append(dict(dataset=j['dataset'],corruption=j['corruption'],regime=j['regime'],seed=j['seed'],batch=bi,size=n,
                 prior_tv=float(np.abs(q-true).sum()/2),absent_class_mass=float(q[true==0].sum()),dominant_class_fraction=float(true.max()),
                 ccn_accuracy=c,matched_hybrid_accuracy=h,normalization_gain_pp=100*(c-h)))
            at+=n
    assert len(provenance)==180
    folder=OUT/'mechanism';folder.mkdir(exist_ok=True);p=folder/'prior_batches.csv'
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    groups=[]
    for ds in CFG['mechanism']['datasets']:
        for reg in CFG['mechanism']['regimes']:
            rs=[r for r in records if r['dataset']==ds and r['regime']==reg];families=[]
            for c in CFG['backbone']['corruptions']:
                cr=[r for r in rs if r['corruption']==c];weight=[r['size'] for r in cr]
                families.append(dict(corruption=c,prior_tv=float(np.average([r['prior_tv'] for r in cr],weights=weight)),
                    gain_pp=float(np.average([r['normalization_gain_pp'] for r in cr],weights=weight))))
            groups.append(dict(dataset=ds,regime=reg,batches=len(rs),
                batch_spearman_tv_vs_gain=corr([r['prior_tv'] for r in rs],[r['normalization_gain_pp'] for r in rs]),
                corruption_mean_spearman_tv_vs_gain=corr([r['prior_tv'] for r in families],[r['gain_pp'] for r in families]),
                corruption_means=families))
    atomic(folder/'prior_analysis.json',dict(complete=True,fingerprint=fp,streams=180,batches=len(records),groups=groups,
         csv_sha256=sha(p),sources=provenance,limits='Descriptive, post-hoc associations; repeated dependent batches, no causal or independent-sample significance claim. Stratified by dataset/order; corruption-level means average seeds.',completed_utc=now()))

class Capture:
    def __init__(self,p,names):
        self.values={};self.handles=[]
        for name in names:self.handles.append(p.model.get_submodule(name).register_forward_hook(self.hook(name)))
    def hook(self,name):
        def fn(module,args,value):
            z=value.detach().double();v,m=torch.var_mean(z,dim=(0,2,3),correction=0)
            self.values[name]=dict(mean=m.cpu().numpy().copy(),std=v.clamp_min(0).sqrt().cpu().numpy().copy(),
                 pooled=z.mean((2,3)).cpu().numpy().copy())
        return fn
    def run(self,p,x):
        self.values={};z=p.model(x);assert torch.isfinite(z).all()
        return z.cpu().numpy().copy(),self.values
    def close(self):
        for h in self.handles:h.remove()

def distance(a,b):
    return float(np.sqrt(((a['mean']-b['mean'])**2+(a['std']-b['std'])**2).sum()/max(float((b['std']**2).sum()),1e-12)))
def separation(x,y):
    if len(np.unique(y))<2:return None
    total=x.mean(0);between=within=0.
    for c in np.unique(y):
        z=x[y==c];m=z.mean(0);between+=len(z)*float(((m-total)**2).sum());within+=float(((z-m)**2).sum())
    return between/max(within,1e-12)

@torch.no_grad()
def features(j):
    fp=identity();folder=OUT/'mechanism/features'/key(j);meta=folder/'summary.json';raw=folder/'moments.npz'
    if meta.exists():
        row=json.loads(meta.read_text());assert row['fingerprint']==fp and row['raw_sha256']==sha(raw);return row
    r,a=focused(j);ds=j['dataset'];p=obtain_predictor(ds,'resnet20');p.model.requires_grad_(False)
    names=[m.name for m in p.layers];selected=[names[0],names[len(names)//2],names[-1]];capture=Capture(p,selected)
    clean,y=clean_data(ds);corrupted,cy=corrupt_data(ds,j['corruption'],5);np.testing.assert_array_equal(cy,y)
    ids=a['indices'];np.testing.assert_array_equal(y[ids],a['labels']);offsets=np.r_[0,np.cumsum(a['batch_sizes'])]
    records=[];arrays={};mismatches=0
    for bi in CFG['mechanism']['batch_indices']:
        start,stop=int(offsets[bi]),int(offsets[bi+1]);ix=ids[start:stop];n=len(ix);assert n==64
        x=tensor_images(corrupted[ix],ds);xc=tensor_images(clean[ix],ds);q=torch.as_tensor(a['internal_priors'][bi:bi+1],device='cuda')
        p.configure('source',n);zc,fc=capture.run(p,xc);zs,fs=capture.run(p,x)
        p.configure('ccn',n,q,alpha=0);zero,_=capture.run(p,x);np.testing.assert_allclose(zero,zs,atol=2e-5,rtol=2e-5)
        p.configure('ccn',n,q,alpha=.5);zz,fz=capture.run(p,x)
        actual=zz.argmax(-1);expected=a['reference_ccn'][start:stop];mismatches+=int((actual!=expected).sum());np.testing.assert_array_equal(actual,expected)
        truth=np.bincount(y[ix],minlength=p.nclass)/n
        for name in selected:
            row=dict(batch=bi,layer=name,classes=int(len(np.unique(y[ix]))),prior_tv=float(np.abs(q.cpu().numpy()[0]-truth).sum()/2),
                corrupted_source_distance=distance(fs[name],fc[name]),ccn_distance=distance(fz[name],fc[name]),
                clean_separation=separation(fc[name]['pooled'],y[ix]),corrupted_source_separation=separation(fs[name]['pooled'],y[ix]),
                ccn_separation=separation(fz[name]['pooled'],y[ix]),clean_accuracy=float((zc.argmax(-1)==y[ix]).mean()),
                corrupted_source_accuracy=float((zs.argmax(-1)==y[ix]).mean()),ccn_accuracy=float((actual==y[ix]).mean()))
            records.append(row)
            for branch,values in [('clean',fc),('corrupted_source',fs),('ccn',fz)]:
                for field,value in values[name].items():arrays[f'b{bi}__{name}__{branch}__{field}']=value
        arrays[f'b{bi}__indices']=ix;arrays[f'b{bi}__labels']=y[ix];arrays[f'b{bi}__prior']=q.cpu().numpy()[0]
    capture.close();npz(raw,**arrays)
    row=dict(complete=True,fingerprint=fp,job=j,layers=selected,records=records,raw_sha256=sha(raw),
        saved_predictions_sha256=r['raw_sha256'],prediction_mismatches=mismatches,alpha_zero_checked=True,
        selection='Prespecified corruption/order/batch indices and first/middle/last BN; all channels retained',completed_utc=now())
    atomic(meta,row);return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prior',action='store_true');ap.add_argument('--jobs');a=ap.parse_args()
    if a.prior:prior_analysis();return
    setup()
    for j in json.loads(Path(a.jobs).read_text()):
        preflight_hold();row=features(j);print(json.dumps(dict(job=j,records=len(row['records']),prediction_mismatches=row['prediction_mismatches'])),flush=True)
if __name__=='__main__':main()
