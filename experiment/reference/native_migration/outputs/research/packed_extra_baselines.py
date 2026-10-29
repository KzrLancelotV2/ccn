"""Vectorize independent streams; equations match the pinned official modules.

No stream shares moments, pseudo-labels, assignments or EM priors with another.
BalancedBN's scatter over observed classes is represented with zero entries for
absent classes; averages retain the official observed-class denominator.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from core import estimate_prior
from extra_baselines import StreamBaselines, balanced_layers, unmix_layers

class PackedBalanced(nn.Module):
    def __init__(self, layers):
        super().__init__()
        first=layers[0]
        self.G=len(layers); self.eps=first.eps; self.eta=first.momentum; self.gamma=first.gamma
        self.weight=deepcopy(first.weight); self.bias=deepcopy(first.bias)
        for name in ['global_mean','global_var','local_mean','local_var']:
            self.register_buffer(name,torch.stack([getattr(l,name) for l in layers]))
        self.labels=None

    def forward(self,flat):
        x=flat.reshape(self.G,-1,*flat.shape[1:])
        G,B,C,H,W=x.shape
        if self.training:
            labels=self.labels
            assert labels is not None and labels.shape==(G,B)
            self.labels=None
            K=self.local_mean.shape[1]
            counts=x.new_zeros(G,K).scatter_add_(1,labels,x.new_ones(G,B))
            m=torch.where(counts>1/self.eta,counts.reciprocal(),self.eta)
            present=(counts>0).sum(1).clamp_min(1).to(x.dtype)
            ix=labels[:,:,None].expand(G,B,C)
            lm=self.local_mean.gather(1,ix)
            delta_pre=x-lm[:,:,:,None,None]
            delta=x.new_zeros(G,K,C).scatter_add_(1,ix,delta_pre.mean((3,4))) * m[:,:,None]
            self.local_mean=self.local_mean+(1-self.gamma)*delta
            self.local_mean=self.local_mean+self.gamma*(delta.sum(1)/present[:,None])[:,None,:]
            dsq=x.new_zeros(G,K,C).scatter_add_(1,ix,delta_pre.square().mean((3,4)))
            self.local_var=self.local_var+(1-self.gamma)*(m[:,:,None]*(dsq-counts[:,:,None]*self.local_var)-delta.square())
            gap=(m[:,:,None]*dsq-delta.square()).sum(1)/present[:,None]
            scale=(m*counts).sum(1)/present
            self.local_var=self.local_var+self.gamma*(gap[:,None,:]-scale[:,None,None]*self.local_var)
            self.global_mean=self.local_mean.mean(1)
            # Official Python code uses torch.var's sample-variance default.
            self.global_var=self.local_var.mean(1)+self.local_mean.var(1)
        x=(x-self.global_mean[:,None,:,None,None])/torch.sqrt(self.global_var[:,None,:,None,None]+self.eps)
        return (self.weight[None,None,:,None,None]*x+self.bias[None,None,:,None,None]).reshape_as(flat)

class PackedUnmix(nn.Module):
    def __init__(self,layers):
        super().__init__()
        first=layers[0]
        self.G=len(layers); self.eps=first.eps; self.momentum=first.momentum
        self.weight=deepcopy(first.weight);self.bias=deepcopy(first.bias)
        for name in ['running_means_mat','running_vars_mat']:
            self.register_buffer(name,torch.stack([getattr(l,name) for l in layers]))

    def forward(self,flat):
        x=flat.reshape(self.G,-1,*flat.shape[1:])
        im=x.mean((3,4)); iv=x.var((3,4),unbiased=False)
        sim=torch.einsum('gbc,gkc->gbk',F.normalize(im,dim=-1),F.normalize(self.running_means_mat,dim=-1))
        p=torch.softmax(sim/.07,dim=-1)[:,:,:,None]
        mm=(1-p)*self.running_means_mat[:,None]+p*im[:,:,None]
        vm=(1-p)*self.running_vars_mat[:,None]+p*iv[:,:,None]
        mean=mm.mean(2)
        var=vm.mean(2)+mm.square().mean(2)-mean.square()
        self.running_means_mat=self.running_means_mat+self.momentum*(p*(im[:,:,None]-self.running_means_mat[:,None])).mean(1)
        self.running_vars_mat=self.running_vars_mat+self.momentum*(p*(iv[:,:,None]-self.running_vars_mat[:,None])).mean(1)
        x=(x-mean[:,:,:,None,None])/torch.sqrt(var[:,:,:,None,None]+self.eps)
        return (x*self.weight[None,None,:,None,None]+self.bias[None,None,:,None,None]).reshape_as(flat)

class PackedStreamBaselines:
    def __init__(self,dataset,architecture,seeds,batch_size=64):
        unique={seed:StreamBaselines(dataset,architecture,seed,batch_size) for seed in dict.fromkeys(seeds)}
        refs=[unique[seed] for seed in seeds]
        self.G=len(seeds)
        self.balanced=deepcopy(refs[0].balanced)
        self.unmix=deepcopy(refs[0].unmix)
        for name,layer in list(self.balanced.named_modules()):
            if isinstance(layer,balanced_layers.BalancedRobustBN2dV5):
                self.balanced.set_submodule(name,PackedBalanced([r.balanced.get_submodule(name) for r in refs]))
        for name,layer in list(self.unmix.named_modules()):
            if isinstance(layer,unmix_layers.UnMixTNS2d):
                self.unmix.set_submodule(name,PackedUnmix([r.unmix.get_submodule(name) for r in refs]))
        self.norms=[l for l in self.balanced.modules() if isinstance(l,PackedBalanced)]
        self.initial_balanced=deepcopy(self.balanced.state_dict())
        self.initial_unmix=deepcopy(self.unmix.state_dict())
        self.reset()

    def reset(self):
        self.balanced.load_state_dict(self.initial_balanced,strict=True)
        self.unmix.load_state_dict(self.initial_unmix,strict=True)
        self.balanced.eval();self.unmix.eval()
        for l in self.norms:l.labels=None

    @torch.inference_mode()
    def predict(self,images):
        B=len(images)//self.G
        assert len(images)==B*self.G
        self.balanced.eval();pre=self.balanced(images)
        for l in self.norms:l.labels=pre.argmax(-1).reshape(self.G,B)
        self.balanced.train();post=self.balanced(images);self.balanced.eval()
        unmix=self.unmix(images)
        def em(v):
            prior=estimate_prior(v,B,'em')
            return (v.reshape(self.G,B,-1)+prior[:,None,:].clamp_min(1e-30).log()).reshape_as(v)
        return [pre,em(pre),post,em(post),unmix,em(unmix)]
