"""Source-only gates: author interface, BDN/COFA arithmetic, state replay."""
import argparse
import copy
import gc
import json
import torch
from torch import nn
from .common import *
from .adapters import source_model,build,forward,author,config


def state(a):
    r={n:v.detach().cpu().clone() for n,v in a.state_dict().items()}
    for n,m in a.model.named_modules():
        for k in ['count_domain','last_x','num_domains']:
            v=getattr(m,k,None)
            if isinstance(v,torch.Tensor):r[n+'.'+k]=v.detach().cpu().clone()
            elif v is not None:r[n+'.'+k]=torch.as_tensor(v).cpu()
    for k in ['last_features1','last_features2','last_features3']:
        v=getattr(a,k);r[k]=v.detach().cpu().clone() if v is not None else torch.empty(0)
    return r


def arithmetic(device):
    mod,bdn=author(device=='cpu');seed(31)
    # Independent per-(domain,class) mixture update, with nontrivial initial means.
    data=torch.randn(8,3,4,4,device=device,dtype=torch.float32)
    label=torch.tensor([0,1,0,2,1,2,0,1],device=device)
    domain=torch.tensor([0,0,1,1,0,1,1,0],device=device)
    lm=torch.randn(6,3,device=device,dtype=torch.float32);lv=torch.rand_like(lm)+2
    dm=torch.empty(2,3,device=device,dtype=torch.float32);dv=torch.empty_like(dm)
    want_m=lm.clone();want_v=lv.clone();momentum=.01
    for k in range(6):
        rows=data[domain*3+label==k]
        if not len(rows):continue
        delta=rows-lm[k][None,:,None,None];shift=momentum*delta.mean((2,3)).sum(0)
        want_m[k]+=shift
        want_v[k]+=momentum*(delta.square().mean((2,3))-lv[k]).sum(0)-shift.square()
    bdn.update_statistics_BDN_2d(lm,lv,dm,dv,momentum,data,label,domain,3,2)
    torch.testing.assert_close(lm,want_m);torch.testing.assert_close(lv,want_v)
    torch.testing.assert_close(dm,want_m.reshape(2,3,3).mean(1))
    torch.testing.assert_close(dv,want_v.reshape(2,3,3).mean(1)+want_m.reshape(2,3,3).var(1))
    # COFA including previous-batch feature and confidence-based fallback.
    a=mod.UNITTA.__new__(mod.UNITTA);nn.Module.__init__(a)
    a.classifier=nn.Linear(5,3).to(device);a.last_features1=None
    prev=None;err=0.
    for count in [4,3]:
        f=torch.randn(count,5,device=device)
        comb=(f+torch.cat([f[:1] if prev is None else prev[None],f[:-1]]))/2
        raw=a.classifier(f).softmax(1);mixed=a.classifier(comb).softmax(1)
        expected=torch.where((raw.max(1).values>=mixed.max(1).values)[:,None],raw,mixed)
        got=a.forward_cofa(f,1);err=max(err,float((got-expected).abs().max().detach()))
        torch.testing.assert_close(got,expected);prev=f[-1]
    # Domain expansion and pruning preserve consistent buffer sizes.
    bn=nn.BatchNorm2d(3).to(device)
    b=bdn.BalancedDomainNormalization2d(bn,3,2,.01,0.,True,False,True,3,'w2').to(device)
    b.expand_domain();assert b.num_domains==3 and b.local_mean.shape==(9,3)
    b.count_domain[:]=torch.tensor([0,3,5],device=device)
    b.prune_domain();assert b.num_domains==2 and b.local_mean.shape==(6,3)
    return dict(independent_bdn_update=True,independent_cofa_max_error=err,domain_expand_prune_checked=True)


def validate(method,name,fp,device='cuda'):
    setup();seed(101);detail=arithmetic(device)
    ds=Source(name,augment=False)
    mixed=np.arange(168);homo=np.flatnonzero(ds.targets==0)[:168]
    x=rgb(ds.images,np.concatenate([mixed,homo]),device)
    batches=[x[:64],x[64:128],x[128:168],x[168:232],x[232:296],x[296:],x[:1],x[:15],x[:16]]
    net=source_model(name,device);p=CFG['profiles'][name]
    wrap=copy.deepcopy(net);classifier=copy.deepcopy(wrap.get_submodule(p['classifier']))
    parent,leaf=p['classifier'].rsplit('.',1);setattr(wrap.get_submodule(parent),leaf,nn.Identity())
    with torch.no_grad():
        err=float((net(batches[0])-classifier(wrap(batches[0]))).abs().max())
    assert err==0.;del wrap,classifier
    # Author first pass uses source running moments exactly before any updates.
    seed(101);a=build(method,name,net);a.model.eval()
    with torch.no_grad():
        source_err=float((net(batches[0])-a.classifier(a.model(batches[0]))).abs().max())
    assert source_err<2e-4,source_err
    del a
    seed(101);a=build(method,name,net);before={n:v.detach().clone() for n,v in a.named_parameters()}
    initial=state(a);outputs=[];traces=[]
    for i,b in enumerate(batches):
        z,t,_=forward(a,method,b);outputs.append(z.cpu());traces.append(t)
        print(json.dumps(dict(profile=name,device=device,source_batch=i,finite=True)),flush=True)
    for n,v in a.named_parameters():assert torch.equal(v,before[n]),n
    assert all(v.grad is None for v in a.parameters())
    end=state(a)
    assert any(n.endswith('domain_mean') and not torch.equal(v,initial[n]) for n,v in end.items() if n in initial)
    # Fresh construction must reset dynamically expanded domains and every memory.
    seed(101);b=build(method,name,net)
    for batch,z,t in zip(batches,outputs,traces):
        zz,tt,_=forward(b,method,batch);assert torch.equal(zz.cpu(),z);assert np.array_equal(tt,t)
    replay=state(b);assert end.keys()==replay.keys()
    for n in end:assert torch.equal(end[n],replay[n]),n
    # Public wrapper returns the same native tuple as direct author invocation.
    seed(101);direct=build(method,name,net)
    dz,dd=direct(batches[0])
    seed(101);wrapped=build(method,name,net);wz,_,_=forward(wrapped,method,batches[0])
    assert torch.equal(dz.detach(),wz)
    result=dict(passed=True,method=method,profile=name,fingerprint=fp,source_only=True,
        exact_reset_replay=True,all_parameters_unchanged=True,no_gradients=True,
        actual_domain_statistics_updates=True,wrapper_max_error=err,source_first_pass_max_error=source_err,
        original_readout_exact=True,mixed_and_homogeneous_source_batches=[len(b) for b in batches],
        device=device if device=='cpu' else torch.cuda.get_device_name(),
        cpu_device_placement_shim=device=='cpu',validated_utc=now(),**detail)
    folder='cpu_validation' if device=='cpu' else 'validation'
    atomic(OUT/folder/f'{method}__{name}.json',result);print(json.dumps(result),flush=True)
    del a,b,direct,wrapped,net,x,ds;gc.collect()
    if device!='cpu':torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',default='unitta');p.add_argument('--profile',required=True);p.add_argument('--device',default='cuda');args=p.parse_args()
    validate(args.method,args.profile,identity(),args.device)

