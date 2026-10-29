"""Independent arithmetic and source-only implementation gates; no target selection."""
import argparse
import gc
import hashlib
import torch
from torch import nn
from .common import *
from .adapters import source_model,batch_model,Refiner,DART,build,forward,artifact
from .train import chunk_order,objective


def state_hash(m):
    h=hashlib.sha256()
    for n,v in m.state_dict().items():h.update(n.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def arithmetic(device):
    seed(9);r=Refiner(3).double().to(device);z=torch.randn(8,3,dtype=torch.float64,device=device)*2
    p=z.softmax(1);f=torch.cat([p.mean(0),(-p.log().sum(1)/3).mean().view(1)])
    torch.testing.assert_close(r.features(z),f)
    w,b=r(z);v=r.layers[2](torch.relu(r.layers[0](f)))
    expected=torch.stack([torch.stack([sum(z[i,k]*v[k*3+j] for k in range(3))+v[9+j] for j in range(3)]) for i in range(8)])
    torch.testing.assert_close(z@w+b,expected)
    with torch.no_grad():
        r.layers[-1].weight.zero_();r.layers[-1].bias.copy_(torch.cat([torch.eye(3,device=device).flatten(),torch.zeros(3,device=device)]))
    w,b=r(z);torch.testing.assert_close(z@w+b,z)
    labels=torch.arange(8,device=device)%3
    loss,ce,reg=objective(r,z,labels,z);assert abs(float(reg))<1e-12
    # Learn a fixed artificial class permutation; optimization must actually work.
    opt=torch.optim.Adam(r.parameters(),lr=.001);initial=float(loss)
    for _ in range(30):
        opt.zero_grad();loss,_,_=objective(r,z,labels,z);loss.backward();opt.step()
    final=float(objective(r,z,labels,z)[0]);assert final<initial
    y=np.repeat(np.arange(10),100)
    a=chunk_order(y,10,250,np.random.default_rng(11));b=chunk_order(y,10,250,np.random.default_rng(11))
    assert np.array_equal(a,b) and np.array_equal(np.sort(a),np.arange(1000))
    return dict(features_cross_entropy_verified=True,affine_orientation_verified=True,identity_recovery=True,optimizer_loss=[initial,final],sampler_full_coverage_and_replay=True)


def run(name,cpu=False):
    setup();seed(101);fp=identity();dev='cpu' if cpu else 'cuda';checks=arithmetic(dev)
    net=source_model(name,dev);before=state_hash(net)
    if cpu:a=DART(net,Refiner(profile(name)['classes']).to(dev),CFG['profiles'][name]['test_logit_scale'])
    else:a=build('dart',name,net)
    ah=state_hash(a);ds=Source(name,augment=False)
    ids=np.arange(64);hom=np.flatnonzero(ds.targets==0)[:64]
    x=rgb(ds.images,ids,dev);xh=rgb(ds.images,hom,dev)
    with torch.no_grad():
        z=a.model(x)*a.scale;w,b=a.refiner(z)
        expected=z@w+b;got,_,_=forward(a,'dart',x);torch.testing.assert_close(got,expected)
        a(xh);torch.testing.assert_close(a(x),got,atol=0,rtol=0)
        for n in [1,15,16,40,64]:
            for xb in [x[:n],xh[:n]]:
                z,t,_=forward(a,'dart',xb);assert z.shape==(n,profile(name)['classes'])
                assert np.isclose(t.sum(),1,atol=1e-6)
    assert state_hash(net)==before and state_hash(a)==ah
    assert all(p.grad is None and not p.requires_grad for p in a.parameters())
    assert all(not m.training for m in a.modules() if isinstance(m,nn.Dropout))
    checks.update(source_only=True,full_and_tail_batches=[1,15,16,40,64],mixed_and_homogeneous=True,no_parameter_or_state_mutation=True,exact_replay=True)
    if not cpu:
        checks['source_refiner_manifest_sha256']=sha(artifact(name)/'COMPLETE.json')
    folder='cpu_validation' if cpu else 'validation'
    atomic(OUT/folder/f'dart__{name}.json',dict(passed=True,fingerprint=fp,profile=name,device=dev,preliminary_random_refiner=cpu,checks=checks,completed_utc=now()))
    print(json.dumps(dict(passed=True,profile=name,device=dev,checks=checks)),flush=True)
    del a,net,ds;gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',default='dart');p.add_argument('--profile',required=True);p.add_argument('--cpu',action='store_true');a=p.parse_args();assert a.method=='dart';run(a.profile,a.cpu)
