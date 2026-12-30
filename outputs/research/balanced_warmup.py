"""Frozen-weight, predict-before-update Balanced BN warmup for calibrated CCN."""
import torch
from core import load_backbone, estimate_prior
from extra_baselines import balanced_layers


class BalancedWarmup:
    def __init__(self, dataset, architecture):
        self.model = load_backbone(dataset, architecture).requires_grad_(False)
        self.nclass = self.model.fc.out_features
        eta, gamma = (.01, 0.) if self.nclass == 10 else (.05, .1)
        for name, layer in list(self.model.named_modules()):
            if isinstance(layer, torch.nn.BatchNorm2d):
                self.model.set_submodule(name, balanced_layers.BalancedRobustBN2dV5(
                    layer, self.nclass, eta, gamma))
        self.model.requires_grad_(False).eval()
        self.layers = [m for m in self.model.modules()
                       if isinstance(m, balanced_layers.BalancedRobustBN2dV5)]
        self.initial = {k: v.clone() for k, v in self.model.state_dict().items()}

    def reset(self):
        self.model.load_state_dict(self.initial, strict=True)
        self.model.eval()
        for layer in self.layers:
            layer.label = None

    @torch.inference_mode()
    def predict(self, images):
        assert not self.model.training and all(m.label is None for m in self.layers)
        return self.model(images)

    @torch.inference_mode()
    def update(self, images, preliminary_logits):
        # Only the warmup's own predictions update memory, after CCN prediction.
        labels = preliminary_logits.argmax(-1)
        for layer in self.layers:
            layer.label = labels
        self.model.train()
        self.model(images)
        self.model.eval()
        assert all(m.label is None for m in self.layers)


@torch.inference_mode()
def correct(predictor, images, warmup_logits, temperature):
    batch = len(images)
    prior = estimate_prior(warmup_logits / temperature, batch, 'em')
    predictor.configure('ccn', batch, prior, alpha=.5)
    logits = predictor.model(images)
    output_prior = estimate_prior(logits, batch, 'em')
    refined = logits + output_prior[0].clamp_min(1e-8).log()
    return logits, refined, prior
