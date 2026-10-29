"""Pinned authors' algorithms, with checkpoint input normalization wrappers."""
from types import SimpleNamespace as NS
import sys,types,math
import torch
from torch import nn
from core import ROOT,HERE,NORMALIZATION,load_backbone
from extra_baselines import load_module,balanced_layers,balanced_updates

TENT=ROOT/'work/third_party/tent';EATA=ROOT/'work/third_party/EATA';TRIBE=ROOT/'work/third_party/TRIBE'
tent=load_module('ccn_native_tent',TENT/'tent.py')
eata=load_module('ccn_native_eata',EATA/'eata.py')
for name,path in [('ccn_full_tribe',TRIBE/'core'),('ccn_full_tribe.utils',TRIBE/'core/utils'),
                  ('ccn_full_tribe.adapter',TRIBE/'core/adapter')]:
    package=types.ModuleType(name);package.__path__=[str(path)];sys.modules[name]=package
sys.modules['ccn_full_tribe.utils.balanced_bn_pyv']=balanced_updates
sys.modules['ccn_full_tribe.utils.bn_layers']=balanced_layers
tribe_utils=load_module('ccn_full_tribe.utils.utils',TRIBE/'core/utils/utils.py')
transforms=load_module('ccn_full_tribe.utils.custom_transforms',TRIBE/'core/utils/custom_transforms.py')
base=load_module('ccn_full_tribe.adapter.base_adapter',TRIBE/'core/adapter/base_adapter.py')
tribe=load_module('ccn_full_tribe.adapter.TRIBE',TRIBE/'core/adapter/TRIBE.py')
OFFICIAL_FILES=[TENT/'tent.py',EATA/'eata.py',EATA/'main.py',TENT/'cfgs/tent.yaml',
 TRIBE/'core/utils/balanced_bn_pyv.py',TRIBE/'core/utils/bn_layers.py',TRIBE/'core/utils/utils.py',
 TRIBE/'core/utils/custom_transforms.py',TRIBE/'core/adapter/base_adapter.py',TRIBE/'core/adapter/TRIBE.py',
 TRIBE/'configs/adapter/TRIBE.yaml']

class InputNormalized(nn.Module):
    def __init__(self,dataset,architecture):
        super().__init__();self.backbone=load_backbone(dataset,architecture)
        mean,std=NORMALIZATION[dataset]
        self.register_buffer('mean',torch.tensor(mean,device='cuda')[None,:,None,None])
        self.register_buffer('std',torch.tensor(std,device='cuda')[None,:,None,None])
    def forward(self,x):return self.backbone((x-self.mean)/self.std)

def tribe_config(dataset):
    K=10 if dataset=='cifar10' else 100
    return NS(OPTIM=NS(STEPS=1),INPUT=NS(SIZE=(32,32)),CORRUPTION=NS(NUM_CLASS=K),
        ADAPTER=NS(TRIBE=NS(ETA=.01 if K==10 else .05,GAMMA=0. if K==10 else .1,
                            H0=.05 if K==10 else .2,LAMBDA=.5)))

def fisher_path(dataset,architecture):return HERE/'results'/f'fisher_{dataset}_{architecture}.pt'

def native(kind,dataset,architecture):
    model=InputNormalized(dataset,architecture)
    if kind=='tribe':
        return tribe.TRIBE(tribe_config(dataset),model,lambda p:torch.optim.Adam(p,lr=.001))
    module=eata if kind=='eata' else tent
    model=module.configure_model(model);params,_=module.collect_params(model)
    optimizer=(torch.optim.Adam(params,lr=.001) if kind=='tent_adam'
               else torch.optim.SGD(params,lr=.005,momentum=.9))
    if kind=='eata':
        fishers=torch.load(fisher_path(dataset,architecture),map_location='cuda',weights_only=True)['fishers']
        return module.EATA(model,optimizer,fishers,fisher_alpha=1.,
                           e_margin=.4*math.log(10 if dataset=='cifar10' else 100),d_margin=.4)
    return module.Tent(model,optimizer)
