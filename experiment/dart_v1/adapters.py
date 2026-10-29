"""Independent DART (Jang & Chung, TMLR2025), BNAdapt variant, Eqs1-4."""
import copy
import json
import torch
from torch import nn
from .common import OUT,CFG,profile,sha
from recent_baselines_v1.adapters import source_model


class Refiner(nn.Module):
    def __init__(self,k):
        super().__init__();self.k=k
        self.layers=nn.Sequential(nn.Linear(k+1,CFG['hidden']),nn.ReLU(),nn.Linear(CFG['hidden'],k*k+k))

    @staticmethod
    def features(z):
        # D(u,p) is cross entropy from uniform to p, NOT prediction entropy.
        logp=z.log_softmax(1)
        return torch.cat([logp.exp().mean(0),-logp.mean().reshape(1)])

    def forward(self,z):
        v=self.layers(self.features(z));k=self.k
        return v[:k*k].reshape(k,k),v[k*k:]


def batch_model(net):
    m=copy.deepcopy(net).eval().requires_grad_(False)
    for b in m.modules():
        if isinstance(b,nn.modules.batchnorm._BatchNorm):
            b.train();b.track_running_stats=False;b.running_mean=None;b.running_var=None
    return m


class DART(nn.Module):
    def __init__(self,net,refiner,scale):
        super().__init__();self.model=batch_model(net);self.refiner=refiner.eval().requires_grad_(False);self.scale=scale

    @torch.no_grad()
    def forward(self,x):
        z=self.model(x)*self.scale
        w,b=self.refiner(z)
        return z@w+b


def artifact(name):
    return OUT/'source_refiners'/name


def build(method,name,net):
    assert method=='dart'
    folder=artifact(name);m=json.loads((folder/'COMPLETE.json').read_text())
    assert m['complete'] and m['fingerprint']==sha(OUT/'FROZEN.json')
    assert sha(folder/'refiner.pt')==m['checkpoint_sha256']
    r=Refiner(profile(name)['classes']).to(next(net.parameters()).device)
    r.load_state_dict(torch.load(folder/'refiner.pt',map_location=next(net.parameters()).device,weights_only=True))
    return DART(net,r,CFG['profiles'][name]['test_logit_scale'])


def forward(a,method,x,diagnostics=True):
    z=a(x)
    assert torch.isfinite(z).all(),'Nonfinite DART output'
    return z,z.softmax(1).mean(0).cpu().numpy().copy(),[]
