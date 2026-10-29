"""Independent implementation of Lim et al., ICLR 2023, Eqs. 2--6.

This is a documented paper reproduction, not released author code.
BN affine values and source moments remain frozen throughout post-training.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T

class TTNBatchNorm(nn.Module):
 def __init__(self,bn,prior):
  super().__init__()
  for n in ('weight','bias','running_mean','running_var'):
   self.register_buffer(n,getattr(bn,n).detach().clone())
  self.register_buffer('prior',prior.detach().to(bn.weight).clone())
  self.alpha=nn.Parameter(self.prior.clone())
  self.eps=bn.eps
 def forward(self,x):
  v,m=torch.var_mean(x,dim=(0,)+tuple(range(2,x.ndim)),correction=0)
  a=self.alpha.clamp(0,1)
  mixed_m=a*m+(1-a)*self.running_mean
  mixed_v=a*v+(1-a)*self.running_var+a*(1-a)*(m-self.running_mean).square()
  shape=(1,-1)+(1,)*(x.ndim-2)
  scale=self.weight*torch.rsqrt(mixed_v+self.eps)
  return x*scale.reshape(shape)+(self.bias-mixed_m*scale).reshape(shape)

def replace_bn(model,prior):
 model.eval().requires_grad_(False)
 layers={n:m for n,m in model.named_modules() if isinstance(m,nn.BatchNorm2d)}
 if set(layers)!=set(prior):raise ValueError('TTN prior keys differ from backbone')
 for name,bn in layers.items():model.set_submodule(name,TTNBatchNorm(bn,prior[name]))
 return model

def prior_augmentation():
 # Types follow TTN A.1. Strengths are explicit reproduction choices: the
 # TTN paper does not fully specify them. They are never selected on target data.
 return T.Compose([T.ColorJitter(.4,.4,.4,.1),T.RandomInvert(.5),T.RandomGrayscale(.2)])

def train_augmentation(dataset):
 if dataset=='imagenet':return prior_augmentation()
 # TRIBE includes CoTTA's transform; retain its parameters, omit GaussianNoise
 # exactly as TTN A.1 requests. The transform is applied independently per image.
 from .baselines import official_modules
 from .models import module_from_file,ROOT
 from types import SimpleNamespace as NS
 official_modules()
 mod=module_from_file('official_tribe.utils.custom_transforms',ROOT/'third_party/TRIBE/core/utils/custom_transforms.py')
 transform=mod.get_tta_transforms(NS(INPUT=NS(SIZE=(32,32))))
 return T.Compose([t for t in transform.transforms if t.__class__.__name__!='GaussianNoise'])

def obtain_prior(model,loader,device):
 model.eval().requires_grad_(False)
 layers={n:m for n,m in model.named_modules() if isinstance(m,nn.BatchNorm2d)}
 for bn in layers.values():bn.weight.requires_grad_(True);bn.bias.requires_grad_(True)
 params=[p for bn in layers.values() for p in (bn.weight,bn.bias)]
 similarities=[torch.zeros_like(p) for p in params]
 augment=prior_augmentation();count=0
 # Eq. 3 averages per-example cosine similarities. A channel's gamma/beta
 # gradient is scalar; use the corresponding 1-D cosine, including zero handling.
 for x,y in loader:
  for xi,yi in zip(x,y):
   clean=xi[None].to(device); shifted=augment(xi)[None].to(device); yi=yi[None].to(device)
   g=torch.autograd.grad(F.cross_entropy(model(clean),yi),params)
   h=torch.autograd.grad(F.cross_entropy(model(shifted),yi),params)
   for acc,u,v in zip(similarities,g,h):
    acc.add_(F.cosine_similarity(u[:,None],v[:,None],dim=1,eps=1e-8))
   count+=1
 if not count:raise ValueError('Empty TTN source prior set')
 sims=[s/count for s in similarities]
 all_values=torch.cat(sims);low=all_values.min();span=(all_values.max()-low).clamp_min(1e-12)
 sims=[(s-low)/span for s in sims]
 prior={name:(1-(sims[2*i]+sims[2*i+1])/2).square().detach() for i,name in enumerate(layers)}
 model.requires_grad_(False)
 return prior

def regularizer(model):
 return torch.cat([(m.alpha-m.prior).square() for m in model.modules() if isinstance(m,TTNBatchNorm)]).mean()

def load_ttn(model,path):
 state=torch.load(path,map_location='cpu',weights_only=True)
 if not state.get('complete'):raise ValueError('TTN post-training incomplete')
 replace_bn(model,state['prior'])
 with torch.no_grad():
  for n,m in model.named_modules():
   if isinstance(m,TTNBatchNorm):m.alpha.copy_(state['alpha'][n])
 return model.eval().requires_grad_(False)
