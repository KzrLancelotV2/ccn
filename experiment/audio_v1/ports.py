"""Audio ports: pinned objectives/state logic, explicit audio augmentations."""
import copy, math
from types import SimpleNamespace as NS
import torch
from torch import nn
from torch.nn import functional as F
from src.baselines import official_modules, BalancedPre, BatchBN
from src.normalization import MomentPredictor, estimate_prior, output_em
from src.models import module_from_file, ROOT
from src.ttn import load_ttn
from audio_v1.common import CFG, classes, new_model, CKPT, job_name

def augment(x):
    """Per-clip log-mel time shift, gain, time mask and frequency mask.

    Deliberately no image flips, color transforms, interpolation or RGB scaling.
    Same augmentation used by the audio TRIBE and TTN ports.
    """
    assert x.ndim==4
    out=x.clone();t=x.shape[2];f=x.shape[3]
    for i in range(len(x)):
        shift=int(torch.randint(-max(1,t//10),max(1,t//10)+1,()).item())
        out[i]=out[i].roll(shift,1)+float(torch.empty(()).uniform_(-6,6))
        fill=out[i].amin();w=int(torch.randint(0,max(2,t//10),()).item());start=int(torch.randint(0,t-w+1,()).item());out[i,:,start:start+w,:]=fill
        w=int(torch.randint(0,9,()).item());start=int(torch.randint(0,f-w+1,()).item());out[i,:,:,start:start+w]=fill
    return out

class CCN:
    def __init__(self,model,cal,ds,attribution=False):
        _,_,layers,_,_=official_modules();a=CFG['adaptation']
        self.warm=BalancedPre(copy.deepcopy(model),classes(ds),a['eta'],a['gamma'],layers)
        device=next(model.parameters()).device
        self.corrector=MomentPredictor(model,cal['moments'],classes(ds),cal['source_prior'].to(device))
        self.temperature=cal['temperature'];self.source_prior=cal['source_prior'].to(device);self.attribution=attribution
        self.last={}
    @torch.no_grad()
    def __call__(self,x):
        self.warm.model.eval();pre=self.warm.model(x)
        q=estimate_prior(pre/self.temperature,self.source_prior)
        self.corrector.configure('ccn',q,alpha=.5);z=self.corrector.model(x)
        self.last={'prior':q,'warmup':pre}
        if self.attribution:
            self.corrector.configure('hybrid',q);self.last['hybrid_shared_prior']=self.corrector.model(x)
            self.corrector.configure('source');self.last['source_shared_input']=self.corrector.model(x)
        for layer in self.warm.norms:layer.label=pre.argmax(-1);layer.train()
        self.warm.model(x);self.warm.model.eval()
        return z

class Hybrid:
    def __init__(self,model,cal,ds):
        self.model=MomentPredictor(model,cal['moments'],classes(ds),cal['source_prior'].to(next(model.parameters()).device))
    def __call__(self,x):return self.model(x,method='hybrid',output_correction=False)

class AMAuTPort(nn.Module):
    """Author loss functions; online one-step adaptation is our protocol port.

    Frozen frontend, full CNN and task head updated. Native prediction is before
    update, left/right time-shift views supply the released objective.
    """
    def __init__(self,model):
        super().__init__();self.model=model.eval();self.cfg=CFG['amaut_port']
        self.losses=module_from_file('audio_author_losses',ROOT/'third_party/DHAuDS/lib/loss.py')
        for p in model.parameters():p.requires_grad_(True)
        for m in [model.backbone.spectrogram_extractor,model.backbone.logmel_extractor,model.backbone.fc_audioset]:m.requires_grad_(False)
        self.opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=self.cfg['lr'],momentum=.9)
        self.args=NS(ent_rate=self.cfg['entropy_rate'],gent_rate=self.cfg['generalized_entropy_rate'],nucnm_rate=self.cfg['nucnm_rate'],mse_rate=self.cfg['consistency_rate'])
    @torch.enable_grad()
    def forward(self,x):
        self.model.eval()
        with torch.no_grad():z=self.model(x)
        self.model.train();t=x.shape[2];k=max(1,int(t*self.cfg['shift_fraction']))
        # Circular temporal shifts correspond to the pinned time_shift operator.
        a=self.model(x.roll(int(torch.randint(0,k+1,()).item()),2));b=self.model(x.roll(-int(torch.randint(0,k+1,()).item()),2))
        loss=sum(self.losses.nucnm(self.args,v)+self.losses.entropy(self.args,v)+self.losses.g_entropy(self.args,v,q=self.cfg['gent_q']) for v in (a,b))+self.losses.mse(self.args,a,b)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite AMAuT-port objective')
        self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step();self.model.eval();self.last_loss=float(loss.detach())
        return z

def build(method,ds,fold,cal=None,attribution=False,model_override=None):
    dest=CKPT/job_name(ds,fold)
    # Model construction initializes unused/random heads before loading weights.
    # Do not let a cold vs warm CPU template cache alter UnMix/augmentation RNG.
    with torch.random.fork_rng(devices=[]):
        model=(new_model(ds,checkpoint=dest/'best.pt') if model_override is None else model_override).eval()
    model.source_training=False
    if method=='source':return model.requires_grad_(False)
    if method=='batch_bn':return BatchBN(model)
    if method=='ccn':return CCN(model,cal,ds,attribution)
    if method=='hybrid_ttn':return Hybrid(model,cal,ds)
    if method=='ttn':return load_ttn(model,dest/'ttn.pt')
    tent,eata,layers,tribe,unmix=official_modules();a=CFG['adaptation'];k=classes(ds)
    if method=='balanced_bn':return BalancedPre(model,k,a['eta'],a['gamma'],layers)
    if method=='unmix_tns':
        unmix.replace_bn_layers(model,K=a['unmix_k'],bs=CFG['batch_size'],bs_max=CFG['batch_size'])
        return model.eval().requires_grad_(False)
    if method=='tribe':
        cfg=NS(OPTIM=NS(STEPS=1),INPUT=NS(SIZE=(32,32)),CORRUPTION=NS(NUM_CLASS=k),ADAPTER=NS(TRIBE=NS(ETA=a['eta'],GAMMA=a['gamma'],H0=a['tribe_h0'],LAMBDA=a['tribe_lambda'])))
        result=tribe.TRIBE(cfg,model,lambda p:torch.optim.Adam(p,lr=a['tribe_lr']))
        result.transform=augment
        return result
    if method in ('tent','eata'):
        impl=tent if method=='tent' else eata;model=impl.configure_model(model);params,_=impl.collect_params(model)
        if method=='tent':return tent.Tent(model,torch.optim.Adam(params,lr=a['tent_lr']))
        device=next(model.parameters()).device
        fisher={n:[v[0].to(device),v[1].to(device)] for n,v in cal['fishers'].items()}
        return eata.EATA(model,torch.optim.SGD(params,lr=a['eata_lr'],momentum=.9),fisher,fisher_alpha=a['eata_fisher_alpha'],e_margin=a['eata_entropy_fraction']*math.log(k),d_margin=a['eata_diversity'])
    if method=='amaut_port':return AMAuTPort(model)
    raise ValueError(method)
