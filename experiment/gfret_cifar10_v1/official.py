"""Unmodified author G-FRET, with a function-preserving source-model interface."""
import importlib.util, sys
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT/'third_party/FRET/FRET'

def author_module():
    name='_official_gfret'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,UPSTREAM/'adapt_algorithm.py')
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module
        spec.loader.exec_module(module)
    return sys.modules[name]

class DividedModel(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.classifier=model.network.fc
        model.network.fc=nn.Identity()
        self.featurizer=model
    def forward(self,x): return self.classifier(self.featurizer(x))
    def predict(self,x): return self(x)

def build(model):
    mod=author_module()
    divided=mod.configure_model(DividedModel(model))
    params,names=mod.collect_params(divided)
    opt=torch.optim.Adam(params,lr=1e-4)
    # Use runner defaults (lambda=100), NOT the class constructor's different default.
    return mod.GFRET(divided,opt,lam_GFRET=100,filter_K=100,GFRET_K=.95,label_consistance=True)
