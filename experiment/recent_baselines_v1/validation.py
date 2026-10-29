"""Source-only gates for every new dataset/model port; no target tuning."""
import argparse
import copy
import gc
import torch
from torch import nn
from torch.nn import functional as F
from .common import *
from .adapters import source_model, DividedModel, build, forward


def validate(method,name,fp):
    setup();seed(101)
    ds=Source(name,augment=False)
    ix=np.concatenate([np.arange(168),np.flatnonzero(ds.targets==0)[:168]])
    x=rgb(ds.images,ix)
    batches=[x[:64],x[64:128],x[128:168],x[168:232],x[232:296],x[296:]]
    net=source_model(name); classes=profile(name)['classes']
    wrap_error=0.; graph_error=0.; zero_error=0.
    if method=='gfret':
        divided=DividedModel(copy.deepcopy(net)).eval()
        with torch.no_grad():
            wrap_error=max(float((net(b)-divided(b)).abs().max()) for b in batches)
        assert wrap_error==0.;del divided
    else:
        # Independent standard TENT update on the same source/model mode.
        plain=copy.deepcopy(net).eval().requires_grad_(False)
        for mod in plain.modules():
            if isinstance(mod,nn.BatchNorm2d):
                mod.requires_grad_(True);mod.track_running_stats=False;mod.running_mean=None;mod.running_var=None
        opt=torch.optim.Adam([p for p in plain.parameters() if p.requires_grad],lr=.001)
        a=build(method,name,net,tau=0)
        for b in batches:
            zp=plain(b);loss=-(zp.softmax(1)*zp.log_softmax(1)).sum(1).mean()
            opt.zero_grad();loss.backward();opt.step()
            za,_,_=forward(a,method,b)
            zero_error=max(zero_error,float((za-zp.detach()).abs().max()))
            torch.testing.assert_close(za,zp.detach(),atol=2e-5,rtol=2e-5)
            for pa,pb in zip(a.model.parameters(),plain.parameters()):torch.testing.assert_close(pa,pb,atol=2e-6,rtol=2e-6)
        del a,plain,opt
    seed(101);a=build(method,name,net)
    frozen={n:p.detach().clone() for n,p in a.model.named_parameters() if not p.requires_grad}
    before={n:p.detach().clone() for n,p in a.model.named_parameters() if p.requires_grad}
    outputs=[];traces=[];prior=None
    for b in batches:
        # Preserve dropout RNG for the VGG port's official training-mode featurizer.
        cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
        with torch.no_grad():
            if method=='gfret':
                features=a.featurizer(b);expected=a.classifier(features)
                pos,neg=a.Compute_presentation(features)
                norm=F.normalize(features,dim=0); off=norm.T@norm-torch.eye(norm.shape[1],device=norm.device)
                degrees=off.abs().sum(1); assert (degrees>0).all()
                scale=degrees.rsqrt();independent=features@(scale[:,None]*off*scale[None,:])
                graph_error=max(graph_error,float((neg-independent).abs().max()))
                torch.testing.assert_close(pos,features,atol=1e-6,rtol=1e-6)
                torch.testing.assert_close(neg,independent,atol=2e-5,rtol=2e-5)
            else:
                base=a.model(b);counts=torch.bincount(base.argmax(1),minlength=classes).float().clamp_min(1e-12)
                bp=counts.sqrt()/counts.sqrt().sum();prior=bp if prior is None else .1*prior+.9*bp
                prior=prior.clamp_min(1e-12);prior=prior/prior.sum();expected=base+prior.log()
        torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng)
        z,trace,losses=forward(a,method,b)
        torch.testing.assert_close(z,expected,atol=2e-6,rtol=2e-6)
        assert all(torch.isfinite(p.grad).all() for p in a.model.parameters() if p.grad is not None)
        outputs.append(z);traces.append(trace)
    for n,p in a.model.named_parameters():
        if n in frozen:assert torch.equal(p,frozen[n]),n
    assert any(not torch.equal(p,before[n]) for n,p in a.model.named_parameters() if n in before)
    seed(101);b=build(method,name,net)
    for batch,z,t in zip(batches,outputs,traces):
        zz,tt,_=forward(b,method,batch)
        assert torch.equal(zz,z);assert np.array_equal(tt,t)
    for pa,pb in zip(a.model.parameters(),b.model.parameters()):assert torch.equal(pa,pb)
    if method=='gfret':assert torch.equal(a.supports,b.supports)
    del a,b
    pilot_equal=None
    if name=='cifar10_resnet20':
        if method=='gfret': from gfret_cifar10_v1.official import build as old_build
        else: from latta_cifar10_v1.official import build as old_build
        seed(101);old=old_build(copy.deepcopy(net));new=build(method,name,net)
        for batch in batches:
            with torch.enable_grad():oz=old(batch).detach()
            nz,_,_=forward(new,method,batch)
            assert torch.equal(oz,nz)
            for pa,pb in zip(old.model.parameters(),new.model.parameters()):assert torch.equal(pa,pb)
        pilot_equal=True;del old,new
    result=dict(passed=True,method=method,profile=name,fingerprint=fp,source_only=True,
                exact_reset_replay=True,frozen_non_normalization_parameters=True,finite_updates=True,
                actual_bn_updates=True,wrapper_max_error=wrap_error,graph_max_error=graph_error,
                tau_zero_independent_tent_max_error=zero_error,pilot_interface_exact=pilot_equal,
                original_readout_validated=True,mixed_and_homogeneous_source_batches=[64,64,40,64,64,40],
                device=torch.cuda.get_device_name(),validated_utc=now())
    atomic(OUT/'validation'/f'{method}__{name}.json',result)
    print(json.dumps(result),flush=True)
    del x,net,ds;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--profile',required=True);a=p.parse_args()
    validate(a.method,a.profile,identity())
