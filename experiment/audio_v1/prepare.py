"""Source-only moments, temperatures, Fisher and TTN post-training."""
import argparse, copy, gc
from torch.utils.data import TensorDataset, DataLoader
from audio_v1.common import *
from audio_v1.ports import augment
from src.baselines import official_modules, BalancedPre, calibrate_fisher
from src.normalization import collect_moments
from src.ttn import replace_bn, TTNBatchNorm, regularizer

def cap_rows(rows,n):
    out=[]
    for c in sorted({r['label'] for r in rows}):
        rr=[r for r in rows if r['label']==c]
        rr.sort(key=lambda r:hashlib.sha256(r['path'].encode()).hexdigest());out+=rr[:n]
    return out

@torch.no_grad()
def mel_data(rows,ds,model):
    xx=[];yy=[]
    for x,y in loader(rows,ds,64,False,8):
        xx.append(model.frontend(x.cuda()).cpu());yy.append(y)
    return torch.cat(xx),torch.cat(yy)

def tensor_loader(data,shuffle=False,batch=64):return DataLoader(TensorDataset(*data),batch_size=batch,shuffle=shuffle)

def ordered_ids(y,regime,seed):
    rng=np.random.default_rng(seed);ids=rng.permutation(len(y));arr=np.asarray(y)
    if regime=='class_sorted':return ids[np.argsort(arr[ids],kind='stable')]
    if regime=='moderate':
        # Sequential class-rich blocks; each class is favored 5:1 in turn.
        # Without replacement: same clips in all three regimes, no duplicates.
        remaining=list(ids);out=[];phase=0;k=int(arr.max()+1)
        while remaining:
            n=min(64,len(remaining));w=np.asarray([5. if arr[i]==phase%k else 1. for i in remaining]);take=rng.choice(len(remaining),n,False,p=w/w.sum())
            out.extend(remaining[i] for i in take);chosen=set(take.tolist());remaining=[v for i,v in enumerate(remaining) if i not in chosen];phase+=1
        return np.asarray(out)
    return ids

@torch.no_grad()
def warmup_logits(base,data,ds):
    _,_,layers,_,_=official_modules();a=CFG['adaptation'];xx,yy=data;zs=[];ys=[]
    for order in CFG['regimes']:
        warm=BalancedPre(copy.deepcopy(base),classes(ds),a['eta'],a['gamma'],layers)
        ids=ordered_ids(yy,order,1701)
        for start in range(0,len(ids),64):
            ii=ids[start:start+64];zs.append(warm(xx[ii].cuda()).cpu());ys.append(yy[ii])
        del warm
    return torch.cat(zs),torch.cat(ys)

def fit_temperature(z,y):
    logt=torch.zeros((),requires_grad=True);opt=torch.optim.LBFGS([logt],lr=.2,max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss=F.cross_entropy(z/logt.exp().clamp(.05,20),y);loss.backward();return loss
    opt.step(closure);return float(logt.exp().clamp(.05,20).detach())

def train_ttn(model,data,dest):
    path=dest/'ttn.pt'
    if path.exists():
        assert torch.load(path,map_location='cpu',weights_only=True)['complete'];return
    seed_all(1701);model.eval().requires_grad_(False)
    layers={n:m for n,m in model.named_modules() if isinstance(m,torch.nn.BatchNorm2d)}
    for bn in layers.values():bn.weight.requires_grad_(True);bn.bias.requires_grad_(True)
    params=[p for bn in layers.values() for p in (bn.weight,bn.bias)];sims=[torch.zeros_like(p) for p in params];xx,yy=data
    chosen=[]
    for c in yy.unique():chosen.extend(torch.where(yy==c)[0][:CFG['ttn']['prior_examples_per_class']].tolist())
    for i in chosen:
        x=xx[i:i+1].cuda();y=yy[i:i+1].cuda()
        u=torch.autograd.grad(F.cross_entropy(model(x),y),params);v=torch.autograd.grad(F.cross_entropy(model(augment(x)),y),params)
        for s,a,b in zip(sims,u,v):s.add_(F.cosine_similarity(a[:,None],b[:,None],dim=1,eps=1e-8))
    sims=[s/len(chosen) for s in sims];allv=torch.cat(sims);lo=allv.min();span=(allv.max()-lo).clamp_min(1e-12);sims=[(s-lo)/span for s in sims]
    prior={n:(1-(sims[2*i]+sims[2*i+1])/2).square().detach() for i,n in enumerate(layers)}
    model.requires_grad_(False);replace_bn(model,prior);opt=torch.optim.Adam([m.alpha for m in model.modules() if isinstance(m,TTNBatchNorm)],lr=CFG['ttn']['lr'])
    history=[]
    for epoch in range(CFG['ttn']['epochs']):
        total=n=0
        for x,y in tensor_loader(data,True):
            x=augment(x.cuda());y=y.cuda();opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(x),y)+CFG['ttn']['regularizer']*regularizer(model)
            if not torch.isfinite(loss):raise RuntimeError('TTN source post-training nonfinite')
            loss.backward();opt.step()
            with torch.no_grad():
                for m in model.modules():
                    if isinstance(m,TTNBatchNorm):m.alpha.clamp_(0,1)
            total+=float(loss.detach())*len(y);n+=len(y)
        history.append(total/n);print('TTN',epoch+1,total/n,flush=True)
    atomic_torch(path,{'complete':True,'prior':{n:v.cpu() for n,v in prior.items()},'alpha':{n:m.alpha.detach().cpu() for n,m in model.named_modules() if isinstance(m,TTNBatchNorm)},'history':history,'checkpoint_sha256':digest(dest/'best.pt')})

def run(ds,fold):
    torch.set_num_threads(8);seed_all(1701);name=job_name(ds,fold);dest=CKPT/name
    source=json.loads((dest/'COMPLETE.json').read_text());assert digest(dest/'best.pt')==source['checkpoint_sha256']
    sp=prepare_splits(ds,fold);rows=sp['roles'];path=dest/'calibration.pt'
    if not path.exists():
        m=new_model(ds,checkpoint=dest/'best.pt')
        moment_data=mel_data(cap_rows(rows['moments'],128),ds,m)
        fit=mel_data(cap_rows(rows['temperature_fit'],128),ds,m);check=mel_data(cap_rows(rows['temperature_check'],128),ds,m)
        moments=collect_moments(m,tensor_loader(moment_data),classes(ds),'cuda')
        z,y=warmup_logits(m,fit,ds);zv,yv=warmup_logits(m,check,ds);temp=fit_temperature(z,y)
        counts=torch.tensor(sp['audit']['train']['class_counts'],dtype=torch.float32);prior=counts/counts.sum()
        # Fisher uses source moment identities, matching the available source budget.
        fisher=calibrate_fisher(copy.deepcopy(m),tensor_loader(moment_data))
        calibration={'complete':True,'moments':moments,'temperature':temp,'source_prior':prior,'fishers':{k:[a.cpu(),b.cpu()] for k,(a,b) in fisher.items()},'checkpoint_sha256':source['checkpoint_sha256'],'fit_nll_before':float(F.cross_entropy(z,y)),'fit_nll_after':float(F.cross_entropy(z/temp,y)),'check_nll_before':float(F.cross_entropy(zv,yv)),'check_nll_after':float(F.cross_entropy(zv/temp,yv)),'fit_logits':z,'fit_labels':y,'check_logits':zv,'check_labels':yv}
        assert calibration['fit_nll_after']<=calibration['fit_nll_before']+1e-5
        atomic_torch(path,calibration);atomic_json(dest/'calibration_summary.json',{k:v for k,v in calibration.items() if isinstance(v,(bool,str,float,int))})
        del m,fit,check,fisher,moment_data;gc.collect();torch.cuda.empty_cache()
    model=new_model(ds,checkpoint=dest/'best.pt');data=mel_data(cap_rows(rows['train'],CFG['ttn']['train_examples_per_class']),ds,model)
    train_ttn(model,data,dest)
    atomic_json(MAN/(name+'_prepared.json'),{'status':'complete','source_sha256':source['checkpoint_sha256'],'calibration_sha256':digest(path),'ttn_sha256':digest(dest/'ttn.pt')})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--fold',type=int,default=0);a=ap.parse_args();run(a.dataset,a.fold)
