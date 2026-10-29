"""Fresh Linux implementation of the saved CCN/Hybrid-TTN equations.
No target labels enter inference. One independent batch per call.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

def estimate_prior(logits, source_prior=None, steps=10):
    classes = logits.shape[-1]
    source = logits.new_full((classes,),1/classes) if source_prior is None else source_prior.to(logits)
    if source.shape != (classes,) or (source <= 0).any():
        raise ValueError("Require a positive source prior for every class")
    source = source/source.sum()
    likelihood = logits.softmax(-1)/source
    prior = logits.new_full((classes,),1/classes)
    for _ in range(steps):
        responsibility = likelihood*prior
        responsibility /= responsibility.sum(-1,keepdim=True).clamp_min(1e-30)
        prior = (responsibility.sum(0)+1/classes)/(len(logits)+1)
    return prior

def output_em(logits, source_prior=None, prior=None):
    classes = logits.shape[-1]
    source = logits.new_full((classes,),1/classes) if source_prior is None else source_prior.to(logits)
    prior = estimate_prior(logits,source) if prior is None else prior.to(logits)
    return logits + prior.clamp_min(1e-8).log() - source.clamp_min(1e-8).log()

def corrected_moments(target_mean, target_var, mixture_mean, mixture_var, source_mean, source_var):
    scale = (target_var.clamp_min(1e-8)/mixture_var.clamp_min(1e-8)).sqrt()
    return target_mean+scale*(source_mean-mixture_mean),scale.square()*source_var

class MomentBN(nn.Module):
    def __init__(self, layer, moments, depth, total):
        super().__init__()
        for name in ("weight","bias","running_mean","running_var"):
            self.register_buffer(name,getattr(layer,name).detach().clone())
        self.register_buffer("class_mean",moments["mean"].to(self.weight))
        self.register_buffer("class_second",moments["second"].to(self.weight))
        variance = (self.class_second-self.class_mean.square()).clamp_min(1e-8)
        scores = (self.class_mean-self.running_mean).square()+(variance.sqrt()-self.running_var.sqrt()).square()
        self.register_buffer("scores",scores)
        self.eps,self.depth,self.total = layer.eps,depth,total
        self.mode,self.alpha,self.prior = "source",.5,None
    def forward(self,x):
        if self.mode == "source":
            return F.batch_norm(x,self.running_mean,self.running_var,self.weight,self.bias,False,0,self.eps)
        axes = (0,)+tuple(range(2,x.ndim))
        variance,mean = torch.var_mean(x,dim=axes,correction=0)
        if self.mode == "hybrid":
            scores = self.prior@self.scores
            freeze = math.ceil(self.depth/self.total*x.shape[1])
            mask = torch.ones_like(mean)
            mask[scores.topk(freeze).indices] = 0
            mean = mask*mean+(1-mask)*self.running_mean
            variance = mask*variance+(1-mask)*self.running_var
        elif self.mode == "ccn":
            mixture = self.prior@self.class_mean
            mixture_var = self.prior@self.class_second-mixture.square()
            mc,vc = corrected_moments(mean,variance,mixture,mixture_var,self.running_mean,self.running_var)
            mean = (1-self.alpha)*self.running_mean+self.alpha*mc
            variance = (1-self.alpha)*self.running_var+self.alpha*vc
        elif self.mode != "batch":
            raise ValueError(self.mode)
        shape = (1,-1)+(1,)*(x.ndim-2)
        scale = self.weight*torch.rsqrt(variance.clamp_min(0)+self.eps)
        return x*scale.reshape(shape)+(self.bias-mean*scale).reshape(shape)

class MomentPredictor:
    def __init__(self, model, moments, classes, source_prior=None):
        self.model,self.classes = model.eval().requires_grad_(False),classes
        self.source_prior = source_prior
        layers = [(n,m) for n,m in model.named_modules() if isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d))]
        if set(n for n,_ in layers) != set(moments):
            raise ValueError("Calibration keys must exactly match backbone BN layers")
        self.layers = []
        for depth,(name,bn) in enumerate(layers,1):
            layer = MomentBN(bn,moments[name],depth,len(layers))
            model.set_submodule(name,layer)
            self.layers.append(layer)
    def configure(self, mode, prior=None, alpha=.5):
        for layer in self.layers:
            layer.mode,layer.prior,layer.alpha = mode,prior,alpha
    @torch.inference_mode()
    def __call__(self,x,method="ccn",output_correction=True,shared_prior=None):
        if method not in ("source","batch","hybrid","ccn"):
            raise ValueError(method)
        if method in ("source","batch"):
            self.configure(method)
            logits = self.model(x)
        else:
            if shared_prior is None:
                uniform = x.new_full((self.classes,),1/self.classes)
                self.configure("hybrid",uniform)
                warmup = self.model(x)
                prior = (F.one_hot(warmup.argmax(-1),self.classes).float().mean(0)
                         if method=="hybrid" else estimate_prior(warmup,self.source_prior))
            else:
                prior = shared_prior.to(x)
            self.configure("hybrid" if method=="hybrid" else "ccn",prior)
            logits = self.model(x)
        return output_em(logits,self.source_prior) if output_correction else logits

@torch.inference_mode()
def collect_moments(model, loader, classes, device="cpu"):
    """Loader must contain ONLY selected clean source-training examples."""
    model.eval()
    layers = {n:m for n,m in model.named_modules() if isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d))}
    sums = {n:torch.zeros(classes,m.num_features,dtype=torch.float64,device=device) for n,m in layers.items()}
    seconds = {n:torch.zeros_like(s) for n,s in sums.items()}
    counts = torch.zeros(classes,dtype=torch.float64,device=device)
    context = {}
    def hook(name):
        def collect(module,args):
            x = args[0].double()
            axes = tuple(range(2,x.ndim))
            mean = x.mean(axes) if axes else x
            second = x.square().mean(axes) if axes else x.square()
            sums[name].index_add_(0,context["labels"],mean)
            seconds[name].index_add_(0,context["labels"],second)
        return collect
    handles = [m.register_forward_pre_hook(hook(n)) for n,m in layers.items()]
    try:
        for x,y in loader:
            y = y.to(device)
            context["labels"] = y
            counts += torch.bincount(y,minlength=classes)
            model(x.to(device))
    finally:
        for handle in handles:
            handle.remove()
    if (counts == 0).any():
        raise ValueError("Source calibration must cover all classes")
    return {n:{"mean":(s/counts[:,None]).float().cpu(),
               "second":(seconds[n]/counts[:,None]).float().cpu()} for n,s in sums.items()}
