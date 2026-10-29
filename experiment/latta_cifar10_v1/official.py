"""Load unchanged author modules; isolate unused DomainNet and logging dependencies."""
import sys, types, importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'third_party/LATTA/classification'

def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, UPSTREAM / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def author_class():
    if '_latta_official' in sys.modules:
        return sys.modules['_latta_official'].TENT_LA_APX
    # Avoid broad __init__ imports of unrelated algorithms/models. No algorithm is replaced.
    names = ['models', 'models.model', 'methods', 'methods.base', 'utils',
             'utils.registry', 'utils.losses', 'wandb']
    previous = {k: sys.modules.get(k) for k in names}
    try:
        for name in ['models', 'methods', 'utils']:
            mod = types.ModuleType(name); mod.__path__ = []
            sys.modules[name] = mod
        domain = types.ModuleType('models.model')
        class UnusedDomainNet(nn.Module):
            def __init__(self, *a, **kw):
                raise RuntimeError('DomainNet is outside this CIFAR pilot')
        domain.ResNetDomainNet126 = UnusedDomainNet
        sys.modules['models.model'] = domain
        logger = types.ModuleType('wandb')
        logger.log = lambda *a, **kw: None
        sys.modules['wandb'] = logger
        load('utils.registry', 'utils/registry.py')
        load('utils.losses', 'utils/losses.py')
        load('methods.base', 'methods/base.py')
        return load('_latta_official', 'methods/experiments/tent_la_apx.py').TENT_LA_APX
    finally:
        for k, old in previous.items():
            if old is None: sys.modules.pop(k, None)
            else: sys.modules[k] = old

def build(model, tau=1.0):
    cfg = NS(FREEZE_LAYERS=[], MODEL=NS(EPISODIC=False, RESET_AFTER_NUM_UPDATES=0),
             CORRUPTION=NS(DATASET='cifar10_c'),
             OPTIM=NS(STEPS=1, METHOD='Adam', LR=.001, BETA=.9, WD=0.),
             TEST=NS(WINDOW_LENGTH=64), MIXED_PRECISION=False,
             LOGIT_ADJUST=NS(TAU=tau, EPSILON=1e-12, ALPHA=.1, WARMUP_STEPS=0,
                            CONFIDENCE_THREASHOLD=.7, ENTROPY_THREASHOLD=.4, TYPE='la'))
    return author_class()(cfg, model, 10)
