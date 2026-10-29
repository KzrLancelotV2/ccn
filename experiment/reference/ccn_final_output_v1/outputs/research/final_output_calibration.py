"""Final-logit temperature followed by unchanged smoothed output EM.

The inference interface accepts no labels and does not mutate CCN or warmup state.
"""
import math
import torch
from core import estimate_prior


def calibrate_output(logits, batch_size, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive')
    if batch_size <= 0 or len(logits) % batch_size:
        raise ValueError('Each packed group must contain one complete batch')
    scaled = logits / temperature
    prior = estimate_prior(scaled, batch_size, 'em', iterations=10)
    refined = (scaled.reshape(-1, batch_size, logits.shape[-1]) +
               prior.clamp_min(1e-8).log()[:, None]).reshape_as(logits)
    return refined, prior
