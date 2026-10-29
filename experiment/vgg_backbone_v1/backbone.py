"""VGG16-BN family confirmation; fixed current CCN and five native baselines."""
import argparse,copy,gc,json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from scipy.optimize import minimize_scalar
from .common import *
from .asset import network,ASSET
from src.models import NormalizeInput
from src.baselines import BalancedPre,official_modules,build_cifar,calibrate_fisher
from src.normalization import MomentPredictor,estimate_prior,collect_moments
from src.vision_study import evaluation_data,stream_indices
from src.data import cifar
CAL=OUT/'backbone/source'

def model():return NormalizeInput(network(),'cifar10').cuda().eval()
def load(name):
    r=torch.load(CAL/(name+'.pt'),map_location='cpu',weights_only=True)
    assert r['fingerprint']==identity();return r
def save(name,**row):
    CAL.mkdir(parents=True,exist_ok=True);p=CAL/(name+'.pt');tmp=p.with_suffix('.pending')
    torch.save(dict(fingerprint=identity(),**row),tmp);tmp.replace(p)
class Warmup:
    def __init__(self):
        _,_,layers,_,_=official_modules();self.w=BalancedPre(model(),10,.01,0.,layers);self.w.model.eval()
        self.initial={n:t.clone() for n,t in self.w.model.state_dict().items()}
    def reset(self):
        self.w.model.load_state_dict(self.initial);self.w.model.eval()
        for layer in self.w.norms:layer.label=None
    @torch.no_grad()
    def predict(self,x):
        assert all(not m.training and m.label is None for m in self.w.norms)
        assert all(not m.training for m in self.w.model.modules() if isinstance(m,nn.Dropout))
        return self.w.model(x)
    @torch.no_grad()
    def update(self,x,z):
        # Keep VGG's frozen dropout disabled; train only the BN memories.
        for m in self.w.norms:m.label=z.argmax(-1);m.train()
        self.w.model(x);self.w.model.eval();assert all(m.label is None for m in self.w.norms)
def predictor():return MomentPredictor(model(),load('moments')['moments'],10)
def baseline(kind):
    fisher=None
    if kind=='eata':fisher={n:[v.cuda() for v in pair] for n,pair in load('fisher')['fishers'].items()}
    return build_cifar(kind,model(),'cifar10',fishers=fisher,batch_size=64)
def rgb(data,ids):return torch.stack([data[int(i)][0] for i in ids]).cuda()

@torch.no_grad()
def source_logits(w,data,y,selected):
    c=CFG['backbone']['calibration'];outputs=[];labels=[]
    for vi,view in enumerate(c['views']):
        for ri,regime in enumerate(c['regimes']):
            w.reset();ids=stream_indices(y,selected,regime,c['seed']);gen=torch.Generator(device='cuda').manual_seed(c['seed']+vi*17+ri)
            cursor=0
            while cursor<len(ids):
                left=len(ids)-cursor;size=min(512,left//64*64) if left>=64 else left;ix=ids[cursor:cursor+size];images=rgb(data,ix)
                if view=='noise_0.05':images=(images+.05*torch.randn(images.shape,device='cuda',generator=gen)).clamp(0,1)
                elif view=='blur_3':images=F.avg_pool2d(F.pad(images,(1,1,1,1),mode='reflect'),3,stride=1)
                for at in range(0,size,64):
                    small=images[at:at+64];z=w.predict(small);outputs.append(z.cpu().numpy());labels.append(y[ix[at:at+64]]);w.update(small,z)
                cursor+=size
    return np.concatenate(outputs),np.concatenate(labels)

def prepare():
    identity();CAL.mkdir(parents=True,exist_ok=True);data=cifar('cifar10',True);y=np.asarray(data.targets)
    rng=np.random.default_rng(1701);ids=np.concatenate([rng.permutation(np.flatnonzero(y==c))[:200] for c in range(10)])
    # One deterministic source partition, reused by moments and Fisher.
    if not (CAL/'moments.pt').exists():
        moments=collect_moments(model(),DataLoader(Subset(data,ids.tolist()),batch_size=128,shuffle=False),10,'cuda')
        save('moments',moments=moments,train_indices=ids.tolist(),checkpoint_sha256=sha(ASSET))
    state=load('moments');np.testing.assert_array_equal(state['train_indices'],ids)
    if not (CAL/'fisher.pt').exists():
        torch.manual_seed(1701);np.random.seed(1701)
        fisher_ids=np.random.default_rng(1701).permutation(ids)
        fish=calibrate_fisher(model(),DataLoader(Subset(data,fisher_ids.tolist()),batch_size=64,shuffle=False))
        save('fisher',fishers={n:[v.cpu() for v in pair] for n,pair in fish.items()},indices=fisher_ids.tolist(),source_order='seed1701_shuffle')
    meta=CAL/'temperature.json';cache=CAL/'temperature_logits.npz';w=Warmup()
    if meta.exists():
        row=json.loads(meta.read_text());assert row['fingerprint']==identity() and row['cache_sha256']==sha(cache)
    else:
        c=CFG['backbone']['calibration'];rng=np.random.default_rng(c['seed']);excluded=set(ids);fit=[];val=[]
        for k in range(10):
            pool=np.asarray([int(i) for i in np.flatnonzero(y==k) if int(i) not in excluded]);selected=rng.permutation(pool)
            fit.extend(selected[:100]);val.extend(selected[100:150])
        fit=np.asarray(fit);val=np.asarray(val);assert not (set(fit)|set(val))&excluded and not set(fit)&set(val)
        fl,fy=source_logits(w,data,y,fit);vl,vy=source_logits(w,data,y,val)
        npz(cache,fit_logits=fl,fit_labels=fy,validation_logits=vl,validation_labels=vy,fit_indices=fit,validation_indices=val)
        fl=torch.from_numpy(fl).double();fy=torch.from_numpy(fy);vl=torch.from_numpy(vl).double();vy=torch.from_numpy(vy)
        def obj(t):return float(F.cross_entropy(fl/np.exp(t),fy))
        result=minimize_scalar(obj,bounds=tuple(np.log(c['temperature_bounds'])),method='bounded',options={'xatol':1e-6});assert result.success
        temp=float(np.exp(result.x));row=dict(fingerprint=identity(),temperature=temp,cache_sha256=sha(cache),source_only=True,
            fit_nll_before=obj(0),fit_nll_after=obj(result.x),validation_nll_before=float(F.cross_entropy(vl,vy)),validation_nll_after=float(F.cross_entropy(vl/temp,vy)),
            fit_indices=fit.tolist(),validation_indices=val.tolist(),excluded_moment_indices=ids.tolist(),fitted_utc=now(),target_results_seen_for_selection=False)
        atomic(meta,row)
    del w;gc.collect();torch.cuda.empty_cache()
    atomic(CAL/'COMPLETE.json',dict(complete=True,fingerprint=identity(),files={p.name:sha(p) for p in CAL.iterdir() if p.is_file() and p.name!='COMPLETE.json'},completed_utc=now()))

def check_source():
    r=json.loads((CAL/'COMPLETE.json').read_text());assert r['complete'] and r['fingerprint']==identity()
    for name,d in r['files'].items():assert sha(CAL/name)==d,name

def preflight():
    fp=identity();check_source();source=load('moments');data=cifar('cifar10',True);xs=[rgb(data,np.asarray(source['train_indices'][:b])) for b in [64,40]]
    t=json.loads((CAL/'temperature.json').read_text())['temperature'];p=predictor();w=Warmup();ref=model()
    # Compare generic port with original adopted AdaptiveBN equations on this family.
    install_cifar();from core import AdaptiveBN,estimate_prior as original_em
    layers=[(n,m) for n,m in ref.named_modules() if isinstance(m,nn.BatchNorm2d)]
    for depth,(name,bn) in enumerate(layers,1):ref.set_submodule(name,AdaptiveBN(bn,name,depth,len(layers),source['moments']))
    maxerr=0.
    with torch.no_grad():
        weights={n:v.clone() for n,v in w.w.model.named_parameters()}
        for x in xs:
            w.reset();state={n:v.clone() for n,v in w.w.model.state_dict().items()};z=w.predict(x)
            assert all(torch.equal(v,state[n]) for n,v in w.w.model.state_dict().items())
            q=estimate_prior(z/t);torch.testing.assert_close(q,original_em(z/t,len(x),'em')[0],atol=2e-6,rtol=2e-5)
            p.configure('source');src=p.model(x);torch.testing.assert_close(src,z,atol=2e-5,rtol=2e-5)
            p.configure('ccn',q,alpha=0);torch.testing.assert_close(p.model(x),src,atol=2e-5,rtol=2e-5)
            for mode in ['ccn','hybrid']:
                p.configure(mode,q,alpha=.5)
                for layer in ref.modules():
                    if isinstance(layer,AdaptiveBN):layer.mode=mode;layer.alpha=.5;layer.prior=q[None];layer.group_size=len(x)
                a=p.model(x);b=ref(x);torch.testing.assert_close(a,b,atol=2e-4,rtol=2e-4);assert torch.equal(a.argmax(-1),b.argmax(-1));maxerr=max(maxerr,float((a-b).abs().max()))
            # The standalone Balanced BN must match the warmup's full update history.
            control=baseline('balanced_bn');cz=control(x);torch.testing.assert_close(cz,z,atol=0,rtol=0)
            w.update(x,z);after=w.predict(x);torch.testing.assert_close(control(x),after,atol=0,rtol=0)
            w.reset();torch.testing.assert_close(w.predict(x),z,atol=0,rtol=0);w.update(x,z);torch.testing.assert_close(w.predict(x),after,atol=0,rtol=0)
            assert all(torch.equal(v,weights[n]) for n,v in w.w.model.named_parameters())
    del p,w,ref,control;gc.collect();torch.cuda.empty_cache()
    gradient=[]
    for kind in ['tent','eata','tribe']:
        outputs=[]
        for replay in range(2):
            torch.manual_seed(101);np.random.seed(101);adapter=baseline(kind);torch.manual_seed(101);np.random.seed(101);zs=[]
            for x in xs:
                with torch.no_grad():z=adapter(x)
                assert z.shape==(len(x),10) and torch.isfinite(z).all();zs.append(z.detach().cpu())
            outputs.append(zs);del adapter;gc.collect();torch.cuda.empty_cache()
        for a,b in zip(*outputs):torch.testing.assert_close(a,b,atol=0,rtol=0)
        gradient.append(kind)
    atomic(OUT/f'backbone/preflight_gpu_{os.environ.get("CUDA_VISIBLE_DEVICES")}.json',dict(passed=True,fingerprint=fp,source_complete_sha256=sha(CAL/'COMPLETE.json'),
       alpha_zero=True,original_ccn_equations_max_error=maxerr,reset_exact=True,balanced_warmup_parity=True,dropout_frozen_in_warmup=True,gradient_replay=gradient,checked_utc=now()))

def run(j):
    fp=identity();path=path_for('backbone',j)
    if path.exists():return verify(path,fp)
    gate=json.loads((OUT/f'backbone/preflight_gpu_{os.environ.get("CUDA_VISIBLE_DEVICES")}.json').read_text());assert gate['passed'] and gate['fingerprint']==fp and gate['source_complete_sha256']==sha(CAL/'COMPLETE.json')
    data,y,base=evaluation_data('cifar10',j['corruption'],5);ids=stream_indices(y,base,j['regime'],j['seed']);values={};priors=[];truth=[];sizes=[]
    torch.manual_seed(j['seed']);np.random.seed(j['seed'])
    if j['kind']=='ccn_bundle':p=predictor();w=Warmup();t=json.loads((CAL/'temperature.json').read_text())['temperature']
    else:p=baseline(j['kind'])
    torch.manual_seed(j['seed']);np.random.seed(j['seed'])
    for at in range(0,len(ids),64):
        ix=ids[at:at+64];x=rgb(data,ix)
        with torch.no_grad():
            if j['kind']=='ccn_bundle':
                warm=w.predict(x);q=estimate_prior(warm/t);p.configure('ccn',q,alpha=.5);ccn=p.model(x)
                p.configure('hybrid',q);hybrid=p.model(x);p.configure('source');src=p.model(x)
                out=dict(ccn=ccn,matched_prior_hybrid=hybrid,balanced_bn=warm,source=src);w.update(x,warm)
                priors.append(q.cpu().numpy());truth.append(np.bincount(y[ix],minlength=10)/len(ix))
            else:out={j['kind']:p(x)}
        for name,z in out.items():
            assert torch.isfinite(z).all();values.setdefault(name,[]).append(z.argmax(-1).cpu().numpy())
        sizes.append(len(ix))
    arrays=dict(indices=ids,labels=y[ids],batch_sizes=np.asarray(sizes),**{n:np.concatenate(v) for n,v in values.items()})
    if priors:arrays.update(internal_priors=np.stack(priors),true_priors=np.stack(truth))
    row=save_result('backbone',j,arrays,dict(architecture='vgg16_bn',checkpoint_sha256=sha(ASSET),source_complete_sha256=sha(CAL/'COMPLETE.json')))
    del p
    if j['kind']=='ccn_bundle':del w
    gc.collect();torch.cuda.empty_cache();return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--preflight',action='store_true');ap.add_argument('--jobs');a=ap.parse_args();setup()
    if a.prepare:prepare();return
    if a.preflight:preflight();return
    check_source()
    for j in json.loads(Path(a.jobs).read_text()):
        preflight_hold();r=run(j);print(json.dumps(dict(job=j,metrics=r['metrics'])),flush=True)
if __name__=='__main__':main()
