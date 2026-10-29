"""Load author files in an isolated namespace; no benchmark algorithm changes."""
import contextlib
import copy
import importlib.util
import io
import sys
import types
from functools import lru_cache
from types import SimpleNamespace as NS
import torch
from torch import nn
from .common import ROOT,CFG,profile
from recent_baselines_v1.adapters import source_model


@lru_cache(maxsize=2)
def author(cpu=False):
    path=ROOT/'third_party/UniTTA/core'
    prefix='unitta_author_cpu' if cpu else 'unitta_author'
    for sub in ['', '.adapter', '.utils']:
        name=prefix+sub
        m=types.ModuleType(name);m.__path__=[str(path/sub.lstrip('.'))];sys.modules[name]=m
    for rel in ['utils/balanced_bn_pyv.py','utils/bn_layers.py','utils/bdn.py',
                'utils/utils.py','adapter/base_adapter.py','adapter/unitta.py']:
        name=prefix+'.'+rel[:-3].replace('/','.')
        p=path/rel;spec=importlib.util.spec_from_file_location(name,p)
        m=importlib.util.module_from_spec(spec);sys.modules[name]=m
        if cpu and rel=='utils/bdn.py':
            # Validation only: change exactly two allocation devices, no math.
            source=p.read_text();assert source.count('device="cuda"')==2
            source=source.replace('device="cuda"','device=bn_layer.running_mean.device',1)
            source=source.replace('device="cuda"','device=self.ori_mean.device',1)
            exec(compile(source,str(p),'exec'),m.__dict__)
        else:spec.loader.exec_module(m)
    return sys.modules[prefix+'.adapter.unitta'],sys.modules[prefix+'.utils.bdn']


def config(name):
    p=CFG['profiles'][name]
    return NS(CORRUPTION=NS(NUM_CLASS=profile(name)['classes']),
        OPTIM=NS(STEPS=1),ADAPTER=NS(UNITTA=NS(ETA=p['eta'],GAMMA=p['gamma'],
        LAYER=p['layer'],CLASSIFIER=p['classifier'],MODE_DOMAIN_PREDICTION='single',
        FILT=True,PRUNE=p['prune'],MAX_DOMAINS=p['max_domains'],DIST_METRIC='w2')))


def build(method,name,net):
    assert method=='unitta'
    model=copy.deepcopy(net);p=CFG['profiles'][name]
    assert isinstance(model.get_submodule(p['layer']),nn.BatchNorm2d)
    assert isinstance(model.get_submodule(p['classifier']),nn.Linear)
    mod,_=author(next(model.parameters()).device.type=='cpu')
    with contextlib.redirect_stdout(io.StringIO()):
        a=mod.UNITTA(config(name),model,lambda params:torch.optim.Adam(params,lr=.001))
    a.to(next(net.parameters()).device)
    return a


def forward(a,method,x,diagnostics=True):
    scores,domain=a(x);scores=scores.detach()
    assert torch.isfinite(scores).all(), 'Nonfinite official UniTTA output'
    assert (scores>=0).all() and (scores<=1).all()
    torch.testing.assert_close(scores.sum(1),torch.ones(len(x),device=x.device),atol=2e-6,rtol=2e-6)
    assert domain.shape==(len(x),) and (domain>=0).all()
    a._last_domain=domain.detach()
    if diagnostics:
        _,bdn=author(x.device.type=='cpu')
        for n,m in a.model.named_modules():
            if isinstance(m,bdn.BalancedDomainNormalization2d):
                assert torch.isfinite(m.domain_mean).all(),n
                assert torch.isfinite(m.domain_var).all() and (m.domain_var>=0).all(),('Invalid domain variance',n)
                assert torch.isfinite(m.local_mean).all() and torch.isfinite(m.local_var).all(),n
                # Returned IDs refer to the domains used in this forward pass;
                # official pruning may already have removed/reindexed them.
        assert all(torch.isfinite(p).all() for p in a.parameters())
    # Common trace is average native probabilities; no loss (gradient-free method).
    return scores,scores.mean(0).cpu().numpy().copy(),[]
