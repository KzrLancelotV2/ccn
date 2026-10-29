"""Independent packed TENT, EATA and full TRIBE streams; no shared adaptive state."""
from copy import deepcopy
import math
import torch
from torch import nn
from torch.nn import functional as F
from core import estimate_prior
from gradient_reference import InputNormalized,balanced_layers,tribe_config,transforms,fisher_path
from packed_extra_baselines import PackedBalanced

KINDS=['tent_adam','tent_sgd','eata','tribe']
METHODS=[name+suffix for name in KINDS for suffix in ['', '_em']]

class PackedBN(nn.Module):
    def __init__(self,bn,G):
        super().__init__();self.G=G;self.eps=bn.eps
        self.weight=nn.Parameter(bn.weight.detach().repeat(G,1));self.bias=nn.Parameter(bn.bias.detach().repeat(G,1))
    def forward(self,x):
        G=self.G;B=x.shape[0]//G;C,H,W=x.shape[1:]
        z=x.reshape(G,B,C,H,W).permute(1,0,2,3,4).reshape(B,G*C,H,W)
        z=F.batch_norm(z,None,None,self.weight.flatten(),self.bias.flatten(),True,0.,self.eps)
        return z.reshape(B,G,C,H,W).permute(1,0,2,3,4).reshape_as(x)

class TrainBalanced(PackedBalanced):
    def __init__(self,bn,G,K,eta,gamma):
        refs=[balanced_layers.BalancedRobustBN2dV5(bn,K,eta,gamma) for _ in range(G)]
        super().__init__(refs)
        self.affine_weight=nn.Parameter(bn.weight.detach().repeat(G,1))
        self.affine_bias=nn.Parameter(bn.bias.detach().repeat(G,1))
        self.weight=nn.Parameter(torch.ones_like(bn.weight),requires_grad=False)
        self.bias=nn.Parameter(torch.zeros_like(bn.bias),requires_grad=False)
    def forward(self,x):
        # Official BalancedBN detaches temporal moments before every forward,
        # but differentiates current-step moment updates through activations.
        for name in ['global_mean','global_var','local_mean','local_var']:
            setattr(self,name,getattr(self,name).detach())
        normalized=super().forward(x).reshape(self.G,-1,*x.shape[1:])
        return (normalized*self.affine_weight[:,None,:,None,None]+self.affine_bias[:,None,:,None,None]).reshape_as(x)

def make_bn_model(dataset,architecture,G,balanced=False):
    model=InputNormalized(dataset,architecture).requires_grad_(False)
    K=model.backbone.fc.out_features;cfg=tribe_config(dataset).ADAPTER.TRIBE
    for name,layer in list(model.named_modules()):
        if isinstance(layer,nn.BatchNorm2d):
            replacement=(TrainBalanced(layer,G,K,cfg.ETA,cfg.GAMMA) if balanced else PackedBN(layer,G))
            model.set_submodule(name,replacement)
    return model

class PackedEntropy:
    def __init__(self,kind,dataset,architecture,G):
        self.kind=kind;self.G=G;self.model=make_bn_model(dataset,architecture,G)
        self.params=[p for p in self.model.parameters() if p.requires_grad]
        self.initial=deepcopy(self.model.state_dict());self.K=self.model.backbone.fc.out_features
        self.fishers=(torch.load(fisher_path(dataset,architecture),map_location='cuda',weights_only=True)['fishers'] if kind=='eata' else None)
        self.reset()
    @torch.no_grad()
    def reset(self):
        self.model.load_state_dict(self.initial);self.model.train()
        self.optimizer=(torch.optim.Adam(self.params,lr=.001) if self.kind=='tent_adam' else
                        torch.optim.SGD(self.params,lr=.005,momentum=.9))
        self.probs=torch.zeros(self.G,self.K,device='cuda');self.has_probs=torch.zeros(self.G,dtype=torch.bool,device='cuda')
        self.velocity={};self.selected=torch.zeros(self.G,device='cuda',dtype=torch.long)
    def predict(self,x):
        B=len(x)//self.G;output=self.model(x);z=output.reshape(self.G,B,-1)
        entropy=-(z.softmax(-1)*z.log_softmax(-1)).sum(-1)
        if self.kind!='eata':
            loss=entropy.mean(1).sum();loss.backward();self.optimizer.step();self.optimizer.zero_grad()
        else:
            margin=.4*math.log(self.K);mask=entropy<margin
            probability=z.softmax(-1)
            sim=F.cosine_similarity(self.probs[:,None,:],probability,dim=-1)
            mask=mask&((~self.has_probs[:,None])|(sim.abs()<.4))
            counts=mask.sum(1);active=counts>0
            with torch.no_grad():
                fresh=(probability*mask[:,:,None]).sum(1)/counts.clamp_min(1)[:,None]
                updated=torch.where(self.has_probs[:,None],.9*self.probs+.1*fresh,fresh)
                self.probs=torch.where(active[:,None],updated,self.probs);self.has_probs|=active;self.selected+=counts
            per_stream=(entropy*torch.exp(margin-entropy.detach())*mask).sum(1)/counts.clamp_min(1)
            for name,param in self.model.named_parameters():
                if name in self.fishers:
                    f,initial=self.fishers[name];per_stream=per_stream+(f[None]*(param-initial[None]).square()).sum(1)
            (per_stream*active).sum().backward()
            # Exactly skip SGD and momentum updates for streams with no selected
            # examples, as the native EATA implementation does.
            with torch.no_grad():
                for p in self.params:
                    if p not in self.velocity:self.velocity[p]=torch.zeros_like(p)
                    v=self.velocity[p];v.copy_(torch.where(active[:,None],.9*v+p.grad,v))
                    p.add_(torch.where(active[:,None],v,0.),alpha=-.005)
            self.model.zero_grad(set_to_none=True)
        return output.detach()

class PackedTribe:
    def __init__(self,dataset,architecture,seeds):
        self.G=len(seeds);self.seeds=seeds;self.cfg=tribe_config(dataset)
        self.student=make_bn_model(dataset,architecture,self.G,balanced=True)
        self.aux=deepcopy(self.student);self.source=deepcopy(self.student).requires_grad_(False)
        # Official TRIBE shares parameters (not moments) between teacher/student.
        for name,param in self.student.named_parameters():
            parent,_,leaf=name.rpartition('.');setattr(self.aux.get_submodule(parent),leaf,param)
        self.params=[p for p in self.student.parameters() if p.requires_grad]
        self.models=[self.student,self.aux,self.source]
        self.initial=[deepcopy(m.state_dict()) for m in self.models]
        self.transform=transforms.get_tta_transforms(self.cfg);self.reset()
    @torch.no_grad()
    def reset(self):
        for model,state in zip(self.models,self.initial):
            model.load_state_dict(state)
            for layer in model.modules():
                if isinstance(layer,TrainBalanced):layer.labels=None
        self.optimizer=torch.optim.Adam(self.params,lr=.001)
        self.rng=[torch.Generator().manual_seed(seed).get_state() for seed in self.seeds]
        self.empty_masks=torch.zeros(self.G,dtype=torch.long,device='cuda')
    def labels(self,model,labels):
        for layer in model.modules():
            if isinstance(layer,TrainBalanced):layer.labels=labels
    def augment(self,x):
        B=len(x)//self.G;result=[]
        # The authors' torchvision pipeline draws CPU random numbers. Preserve
        # independent stream RNGs and the caller's global random state.
        state=torch.random.get_rng_state()
        try:
            for g in range(self.G):
                torch.random.set_rng_state(self.rng[g]);result.append(self.transform(x[g*B:(g+1)*B]))
                self.rng[g]=torch.random.get_rng_state()
        finally:torch.random.set_rng_state(state)
        return torch.cat(result)
    def predict(self,x):
        B=len(x)//self.G;K=self.cfg.CORRUPTION.NUM_CLASS
        with torch.no_grad():
            self.aux.eval();pre=self.aux(x);labels=pre.argmax(-1).reshape(self.G,B)
            augmented=self.augment(x)
        for model in self.models:model.train();self.labels(model,labels)
        teacher=self.aux(x).reshape(self.G,B,K)
        student=self.student(augmented).reshape(self.G,B,K)
        with torch.no_grad():anchor=self.source(x).reshape(self.G,B,K)
        entropy=-(teacher.softmax(-1)*teacher.log_softmax(-1)).sum(-1)
        mask=entropy<self.cfg.ADAPTER.TRIBE.H0*math.log(K);count=mask.sum(1)
        self.empty_masks+=count==0
        ce=F.cross_entropy(student.flatten(0,1),teacher.detach().argmax(-1).flatten(),reduction='none').reshape(self.G,B)
        mse=(teacher-anchor).square().mean(-1)
        # An empty indexed mean in native TRIBE produces NaN loss but zero
        # gradients. Use a zero masked mean with exactly the same zero gradients;
        # still call Adam, including momentum decay, even for empty selections.
        loss=((ce+.5*mse)*mask).sum(1)/count.clamp_min(1)
        self.optimizer.zero_grad();loss.sum().backward();self.optimizer.step()
        return pre.detach()

class GradientBaselines:
    def __init__(self,dataset,architecture,seeds,batch_size=64):
        self.G=len(seeds)
        self.models=[PackedEntropy(k,dataset,architecture,self.G) for k in KINDS[:-1]]
        self.models.append(PackedTribe(dataset,architecture,seeds))
    def reset(self):
        for model in self.models:model.reset()
    def predict(self,x):
        B=len(x)//self.G;outputs=[]
        for model in self.models:
            logits=model.predict(x);prior=estimate_prior(logits,B,'em')
            outputs.extend([logits,(logits.reshape(self.G,B,-1)+prior.clamp_min(1e-8).log()[:,None]).reshape_as(logits)])
        return outputs

def make_predictor(dataset,architecture,seeds,batch_size):
    return GradientBaselines(dataset,architecture,seeds,batch_size)
