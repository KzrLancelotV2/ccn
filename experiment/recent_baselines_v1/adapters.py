"""Unchanged author algorithms with the shared paper model interfaces."""
import contextlib
import copy
import io
from types import SimpleNamespace as NS
import torch
from torch import nn
from latta_cifar10_v1.official import author_class
from gfret_cifar10_v1.official import author_module
from gfret_cifar10_v1.validation import checked_forward
from note_paper_v1.common import profile


def source_model(name, device='cuda'):
    p = profile(name)
    if p['architecture'] == 'resnet20':
        from src.models import vision_model
        return vision_model(p['dataset'], 'resnet20', device)
    if p['dataset'] == 'tiny':
        from tiny_v1.common import model
        return model(device)
    from src.models import NormalizeInput
    from vgg_backbone_v1.asset import network
    return NormalizeInput(network(), 'cifar10').to(device).eval()


class DividedModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        network = model.network if hasattr(model, 'network') else model.model
        if hasattr(network, 'fc'):
            self.classifier = network.fc
            network.fc = nn.Identity()
        else:
            # Keep both hidden VGG classifier layers inside the feature extractor.
            self.classifier = network.classifier[-1]
            assert isinstance(self.classifier, nn.Linear)
            network.classifier[-1] = nn.Identity()
        self.featurizer = model

    def forward(self, x):
        return self.classifier(self.featurizer(x))

    def predict(self, x):
        return self(x)


def build(method, name, net, tau=1.0):
    model = copy.deepcopy(net)
    if method == 'gfret':
        official = author_module()
        divided = official.configure_model(DividedModel(model))
        params, _ = official.collect_params(divided)
        return official.GFRET(divided, torch.optim.Adam(params, lr=1e-4),
                              lam_GFRET=100, filter_K=100, GFRET_K=.95, label_consistance=True)
    p = profile(name)
    cfg = NS(FREEZE_LAYERS=[], MODEL=NS(EPISODIC=False, RESET_AFTER_NUM_UPDATES=0),
             CORRUPTION=NS(DATASET=p['dataset']+'_c'),
             OPTIM=NS(STEPS=1, METHOD='Adam', LR=.001, BETA=.9, WD=0.),
             TEST=NS(WINDOW_LENGTH=64), MIXED_PRECISION=False,
             LOGIT_ADJUST=NS(TAU=tau, EPSILON=1e-12, ALPHA=.1, WARMUP_STEPS=0,
                            CONFIDENCE_THREASHOLD=.7, ENTROPY_THREASHOLD=.4, TYPE='la'))
    with contextlib.redirect_stdout(io.StringIO()):
        return author_class()(cfg, model, p['classes'])


def forward(a, method, x, diagnostics=True):
    if method == 'gfret':
        if diagnostics:
            z, losses = checked_forward(a, x)
        else:
            z, losses = a(x).detach(), []
        trace = torch.bincount(a.output_labels.argmax(1), minlength=a.num_classes)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            z = a(x).detach()
        losses = [float(a.loss.detach())]
        trace = a._prior.detach()
        assert torch.isfinite(a.loss).all()
    assert torch.isfinite(z).all()
    if diagnostics:
        assert all(torch.isfinite(p).all() for p in a.model.parameters())
    return z, trace.cpu().numpy().copy(), losses
