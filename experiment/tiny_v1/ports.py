import math
from types import SimpleNamespace as NS
import torch
from src.baselines import official_modules, BalancedPre, BatchBN
from src.normalization import MomentPredictor,estimate_prior
from src.ttn import load_ttn
from .common import model,source_load,CAL

class Warmup:
    def __init__(self):
        _,_,layers,_,_=official_modules()
        self.w=BalancedPre(model(),200,.05,.1,layers)
        # Replacement modules start in train mode even when their parent was eval.
        # Match the adopted CIFAR warmup: predict before any memory update.
        self.w.model.eval()
    @torch.no_grad()
    def predict(self,x):
        assert not self.w.model.training and all(not n.training and n.label is None for n in self.w.norms)
        return self.w.model(x)
    @torch.no_grad()
    def update(self,x,z):
        for layer in self.w.norms: layer.label=z.argmax(-1)
        self.w.model.train();self.w.model(x);self.w.model.eval()
        assert all(n.label is None for n in self.w.norms)

class CCN:
    def __init__(self,controls=True):
        self.warm=Warmup();self.p=MomentPredictor(model(),source_load('moments')['moments'],200)
        self.temperature=source_load('temperature')['temperature'];self.controls=controls;self.last_prior=None
    @torch.no_grad()
    def __call__(self,x):
        warm=self.warm.predict(x);q=estimate_prior(warm/self.temperature)
        self.p.configure('ccn',q,alpha=.5);z=self.p.model(x)
        result={'native':z}
        if self.controls:
            self.p.configure('hybrid',q);result['matched_prior_hybrid']=self.p.model(x)
        self.warm.update(x,warm);self.last_prior=q.detach()
        return result

def build(method):
    if method=='ccn': return CCN()
    net=model()
    if method=='source': return net
    if method=='batch_bn': return BatchBN(net)
    if method=='hybrid_ttn':
        p=MomentPredictor(net,source_load('moments')['moments'],200)
        return lambda x:p(x,'hybrid',False)
    if method=='ttn': return load_ttn(net,CAL/'ttn.pt')
    tent,eata,layers,tribe,unmix=official_modules()
    if method=='balanced_bn': return BalancedPre(net,200,.05,.1,layers)
    if method=='unmix_tns':
        unmix.replace_bn_layers(net,K=16,bs=64,bs_max=64)
        return net.eval().requires_grad_(False)
    if method=='tribe':
        cfg=NS(OPTIM=NS(STEPS=1),INPUT=NS(SIZE=(64,64)),CORRUPTION=NS(NUM_CLASS=200),ADAPTER=NS(TRIBE=NS(ETA=.05,GAMMA=.1,H0=.2,LAMBDA=.5)))
        return tribe.TRIBE(cfg,net,lambda p:torch.optim.Adam(p,lr=.001))
    if method in ('tent','eata'):
        impl=tent if method=='tent' else eata
        net=impl.configure_model(net);params,_=impl.collect_params(net)
        if method=='tent': return tent.Tent(net,torch.optim.Adam(params,lr=.001))
        fishers={k:[v.to('cuda:0') for v in pair] for k,pair in source_load('fisher')['fishers'].items()}
        return eata.EATA(net,torch.optim.SGD(params,lr=.005,momentum=.9),fishers,fisher_alpha=1.,e_margin=.4*math.log(200),d_margin=.4)
    raise ValueError(method)

def call(p,x):
    # Official gradient adapters enable gradients internally. Forward-only methods
    # stay no-grad, avoiding memory use without changing update/readout timing.
    with torch.no_grad(): result=p(x)
    return result if isinstance(result,dict) else {'native':result}
