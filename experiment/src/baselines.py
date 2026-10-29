"""Load pinned author implementations without importing unrelated training frameworks."""
from copy import deepcopy
from types import SimpleNamespace as NS
import math
import sys
import types
import torch
from torch import nn
from .models import ROOT,module_from_file

def official_modules():
    paths = ROOT/"third_party"
    tent = module_from_file("official_tent",paths/"tent/tent.py")
    eata = module_from_file("official_eata",paths/"EATA/eata.py")
    prefix = "official_tribe"
    for suffix,relative in [("","core"),(".utils","core/utils"),(".adapter","core/adapter")]:
        name = prefix+suffix
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(paths/"TRIBE"/relative)]
            sys.modules[name] = package
    modules = {}
    for suffix,relative in [
        ("utils.balanced_bn_pyv","core/utils/balanced_bn_pyv.py"),
        ("utils.bn_layers","core/utils/bn_layers.py"),
        ("utils.utils","core/utils/utils.py"),
        ("utils.custom_transforms","core/utils/custom_transforms.py"),
        ("adapter.base_adapter","core/adapter/base_adapter.py"),
        ("adapter.TRIBE","core/adapter/TRIBE.py")]:
        modules[suffix] = module_from_file(prefix+"."+suffix,paths/"TRIBE"/relative)
    assert modules["utils.bn_layers"].balanced_bn is modules["utils.balanced_bn_pyv"]
    unmix = module_from_file("official_unmixtns",paths/"unmixtns/tta_experiments/unmixtns.py")
    return tent,eata,modules["utils.bn_layers"],modules["adapter.TRIBE"],unmix

class BalancedPre(nn.Module):
    """Released BalancedBN Python implementation, frozen weights, native pre-update readout."""
    def __init__(self,model,classes,eta,gamma,layers):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.norms = []
        for name,bn in list(model.named_modules()):
            if isinstance(bn,nn.BatchNorm2d):
                layer = layers.BalancedRobustBN2dV5(bn,classes,eta,gamma)
                model.set_submodule(name,layer)
                self.norms.append(layer)
        self.model.requires_grad_(False)
    @torch.no_grad()
    def forward(self,x):
        self.model.eval()
        result = self.model(x)
        for layer in self.norms:
            layer.label = result.argmax(-1)
            layer.train()
        self.model(x)
        self.model.eval()
        return result

class BatchBN(nn.Module):
    """Population batch statistics with frozen parameters and no persistent update."""
    def __init__(self, model):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        for m in model.modules():
            if isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d)):
                m.running_mean = None
                m.running_var = None
                m.track_running_stats = False
    def forward(self,x):
        return self.model(x)

def build_cifar(method,model,dataset,fishers=None,batch_size=64):
    """CIFAR frozen settings and separately documented ImageNet author defaults."""
    if dataset not in ("cifar10","cifar100","imagenet"):
        raise ValueError("New-dataset hyperparameters must be frozen explicitly")
    classes = {"cifar10":10,"cifar100":100,"imagenet":1000}[dataset]
    if method=="source":
        return model.eval().requires_grad_(False)
    if method=="batch_bn":
        return BatchBN(model)
    tent,eata,layers,tribe,unmix = official_modules()
    eta,gamma,h0 = {10:(.01,0.,.05),100:(.05,.1,.2),1000:(.5,.5,.4)}[classes]
    if method=="balanced_bn":
        return BalancedPre(model,classes,eta,gamma,layers)
    if method=="unmix_tns":
        unmix.replace_bn_layers(model,K=16,bs=batch_size,bs_max=64)
        return model.eval().requires_grad_(False)
    if method=="tribe":
        size=224 if dataset=='imagenet' else 32
        cfg = NS(OPTIM=NS(STEPS=1),INPUT=NS(SIZE=(size,size)),CORRUPTION=NS(NUM_CLASS=classes),
            ADAPTER=NS(TRIBE=NS(ETA=eta,GAMMA=gamma,H0=h0,LAMBDA=.5)))
        return tribe.TRIBE(cfg,model,lambda p:torch.optim.Adam(p,lr=.0005 if dataset=='imagenet' else .001))
    if method in ("tent","eata"):
        impl = tent if method=="tent" else eata
        model = impl.configure_model(model)
        params,_ = impl.collect_params(model)
        if dataset=='imagenet':
            # EATA's released ImageNet runner uses SGD for both TENT and EATA.
            opt=torch.optim.SGD(params,lr=.00025,momentum=.9)
        else:
            opt = torch.optim.Adam(params,lr=.001) if method=="tent" else torch.optim.SGD(params,lr=.005,momentum=.9)
        if method=="tent":
            return tent.Tent(model,opt)
        if fishers is None:
            raise ValueError("EATA requires a clean source-training Fisher calibration")
        return eata.EATA(model,opt,fishers,fisher_alpha=2000. if dataset=='imagenet' else 1.,e_margin=.4*math.log(classes),d_margin=.05 if dataset=='imagenet' else .4)
    raise ValueError(method)

def calibrate_fisher(model,loader):
    """Native mean squared minibatch pseudo-label gradients; no optimizer steps."""
    _,eata,_,_,_ = official_modules()
    model = eata.configure_model(model)
    params,names = eata.collect_params(model)
    sums = {n:torch.zeros_like(p) for n,p in zip(names,params)}
    batches = 0
    device = next(model.parameters()).device
    for x,_ in loader:
        model.zero_grad(set_to_none=True)
        outputs = model(x.to(device))
        torch.nn.functional.cross_entropy(outputs,outputs.argmax(-1)).backward()
        for name,p in zip(names,params):
            if p.grad is not None:
                sums[name] += p.grad.detach().square()
        batches += 1
    if not batches:
        raise ValueError("Empty Fisher loader")
    model.zero_grad(set_to_none=True)
    return {n:[sums[n]/batches,p.detach().clone()] for n,p in zip(names,params)}
