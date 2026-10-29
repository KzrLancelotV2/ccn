"""Source-only intermediate training, frozen backbone, resumable each epoch."""
import argparse
import os
import time
import torch
from torch.nn import functional as F
from .common import *
from .adapters import source_model,batch_model,Refiner,artifact


def chunk_order(y,delta,chunks,rng):
    slots=[[] for _ in range(chunks)]
    for c in np.unique(y):
        ids=rng.permutation(np.flatnonzero(y==c))
        weights=rng.dirichlet(np.full(chunks,delta))
        for slot,part in zip(slots,np.split(ids,(np.cumsum(weights)[:-1]*len(ids)).astype(int))):
            slot.extend(part)
    order=np.concatenate([rng.permutation(s).astype(np.int64) for s in slots])
    assert np.array_equal(np.sort(order),np.arange(len(y)))
    return order


def objective(r,zi,yi,zb):
    w,b=r(zi);wb,bb=r(zb)
    ce=F.cross_entropy(zi@w+b,yi)
    reg=F.mse_loss(wb,torch.eye(r.k,device=zi.device,dtype=zi.dtype))+bb.square().mean()
    return ce+CFG['regularization']*reg,ce,reg


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp);os.replace(tmp,path)


def prepared(name,fp):
    p=artifact(name)/'COMPLETE.json'
    if not p.exists():return False
    m=json.loads(p.read_text());assert m['complete'] and m['fingerprint']==fp
    assert sha(p.parent/'refiner.pt')==m['checkpoint_sha256']
    return True


def train(name):
    setup();fp=identity();folder=artifact(name)
    if prepared(name,fp):return
    folder.mkdir(parents=True,exist_ok=True);seed(CFG['source_seed']);p=CFG['profiles'][name]
    ds=Source(name,augment=False);assert np.bincount(ds.targets).min()==np.bincount(ds.targets).max()
    net=batch_model(source_model(name));r=Refiner(profile(name)['classes']).cuda()
    opt=torch.optim.Adam(r.parameters(),lr=CFG['lr']);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=p['epochs'])
    resume=folder/'resume.pt';start=0;history=[];elapsed=0.
    if resume.exists():
        m=torch.load(resume,weights_only=False);assert m['fingerprint']==fp
        r.load_state_dict(m['refiner']);opt.load_state_dict(m['optimizer']);sched.load_state_dict(m['scheduler'])
        start=m['epoch'];history=m['history'];elapsed=m['elapsed_seconds']
    for epoch in range(start,p['epochs']):
        hold();tic=time.perf_counter();rng=np.random.default_rng(CFG['source_seed']+epoch)
        order=chunk_order(ds.targets,p['delta'],p['chunks'],rng);iid=rng.permutation(len(ds))
        totals=[]
        for at in range(0,len(ds),64):
            hold();ids=order[at:at+64];bid=iid[at:at+64]
            with torch.no_grad():
                zi=net(rgb(ds.images,ids));zb=net(rgb(ds.images,bid))
            yi=torch.tensor(ds.targets[ids],device='cuda')
            opt.zero_grad(set_to_none=True);loss,ce,reg=objective(r,zi,yi,zb)
            assert torch.isfinite(loss);loss.backward()
            assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in r.parameters())
            assert all(x.grad is None for x in net.parameters())
            opt.step();totals.append([float(loss),float(ce),float(reg)])
        sched.step();torch.cuda.synchronize();elapsed+=time.perf_counter()-tic
        row=dict(epoch=epoch+1,losses=np.mean(totals,axis=0).tolist(),lr=sched.get_last_lr()[0]);history.append(row)
        save(resume,dict(fingerprint=fp,epoch=epoch+1,refiner=r.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=history,elapsed_seconds=elapsed))
        atomic(folder/'progress.json',dict(profile=name,epoch=epoch+1,epochs=p['epochs'],fingerprint=fp,elapsed_seconds=elapsed,updated_utc=now()))
        print(json.dumps(row),flush=True)
    assert all(torch.isfinite(x).all() for x in r.parameters())
    save(folder/'refiner.pt',{k:v.cpu() for k,v in r.state_dict().items()})
    atomic(folder/'COMPLETE.json',dict(complete=True,profile=name,fingerprint=fp,checkpoint_sha256=sha(folder/'refiner.pt'),epochs=p['epochs'],history=history,source_samples=len(ds),source_labels_sha256=ahash(ds.targets),source_seed=CFG['source_seed'],elapsed_seconds=elapsed,device=torch.cuda.get_device_name(),target_data_used=False,completed_utc=now()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profile',required=True);a=p.parse_args();train(a.profile)
