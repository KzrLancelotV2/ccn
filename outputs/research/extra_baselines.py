"""Pinned official normalization modules, with frozen-weight stream adapters.

BalancedBN returns both TRIBE's predict-before-update output and an additional
current-batch readout. Neither includes the full TRIBE self-training algorithm.
UnMix-TNS uses the official Source + UnMix configuration (no optimizer).
"""
import importlib.util
import sys
import types
import torch
from core import ROOT, load_backbone, estimate_prior

TRIBE = ROOT / 'work/third_party/TRIBE'
UNMIX = ROOT / 'work/third_party/unmixtns'
OFFICIAL_FILES = [TRIBE/'core/utils/balanced_bn_pyv.py', TRIBE/'core/utils/bn_layers.py',
                  UNMIX/'tta_experiments/unmixtns.py']
METHODS = ['balanced_bn_pre', 'balanced_bn_pre_em', 'balanced_bn_post',
           'balanced_bn_post_em', 'unmix_tns', 'unmix_tns_em']

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

# Load only the official layers; avoid importing the authors' training framework.
_package = types.ModuleType('ccn_official_tribe')
_package.__path__ = [str(TRIBE/'core/utils')]
sys.modules[_package.__name__] = _package
balanced_updates = load_module('ccn_official_tribe.balanced_bn_pyv', OFFICIAL_FILES[0])
balanced_layers = load_module('ccn_official_tribe.bn_layers', OFFICIAL_FILES[1])
assert balanced_layers.balanced_bn is balanced_updates, 'Require pinned Python implementation'
unmix_layers = load_module('ccn_official_unmix', OFFICIAL_FILES[2])

def add_em(logits):
    prior = estimate_prior(logits, len(logits), 'em')[0]
    return logits + prior.clamp_min(1e-30).log()

class StreamBaselines:
    def __init__(self, dataset, architecture, seed, batch_size=64):
        self.balanced = load_backbone(dataset, architecture).requires_grad_(False)
        self.unmix = load_backbone(dataset, architecture).requires_grad_(False)
        nclass = self.balanced.fc.out_features
        eta, gamma = (.01, 0.) if nclass == 10 else (.05, .1)
        for name, layer in list(self.balanced.named_modules()):
            if isinstance(layer, torch.nn.BatchNorm2d):
                replacement = balanced_layers.BalancedRobustBN2dV5(layer, nclass, eta, gamma)
                self.balanced.set_submodule(name, replacement)
        torch.manual_seed(seed)
        unmix_layers.replace_bn_layers(self.unmix, K=16, bs=batch_size, bs_max=64)
        self.balanced.requires_grad_(False).eval()
        self.unmix.requires_grad_(False).eval()
        self.balanced_norms = [m for m in self.balanced.modules()
                              if isinstance(m, balanced_layers.BalancedRobustBN2dV5)]
        self.initial_balanced = {k: v.clone() for k,v in self.balanced.state_dict().items()}
        self.initial_unmix = {k: v.clone() for k,v in self.unmix.state_dict().items()}

    def reset(self):
        self.balanced.load_state_dict(self.initial_balanced, strict=True)
        self.unmix.load_state_dict(self.initial_unmix, strict=True)
        self.balanced.eval()
        self.unmix.eval()
        for m in self.balanced_norms:
            m.label = None

    @torch.inference_mode()
    def predict(self, images):
        # Official TRIBE ordering: predict with current global moments, infer
        # pseudo-labels, then update moments in a second forward pass.
        self.balanced.eval()
        pre = self.balanced(images)
        labels = pre.argmax(-1)
        for m in self.balanced_norms:
            m.label = labels
        self.balanced.train()
        post = self.balanced(images)
        self.balanced.eval()
        unmix = self.unmix(images)
        return [pre, add_em(pre), post, add_em(post), unmix, add_em(unmix)]
