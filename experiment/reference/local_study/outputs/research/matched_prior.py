"""Factorial attribution study with one shared warm-up and matched priors."""
import torch
from core import obtain_predictor, estimate_prior

METHODS = [f'{norm}_{prior}_{output}' for norm in ['hybrid','ccn']
           for prior in ['hard','em'] for output in ['none','fixed','refined']]

def make_predictor(dataset,architecture,seeds,batch_size):
    return MatchedPrior(dataset,architecture,len(seeds))

class MatchedPrior:
    def __init__(self, dataset, architecture, groups):
        self.predictor = obtain_predictor(dataset, architecture)
        self.groups = groups

    def reset(self):
        pass  # All statistics are computed afresh from each batch.

    @torch.inference_mode()
    def predict(self, images):
        p = self.predictor
        B = len(images) // self.groups
        assert B*self.groups == len(images)
        uniform = images.new_full((self.groups,p.nclass),1/p.nclass)
        p.configure('hybrid',B,uniform)
        warmup = p.model(images)
        priors = {kind:estimate_prior(warmup,B,kind) for kind in ['hard','em']}
        outputs = []
        for norm in ['hybrid','ccn']:
            for kind in ['hard','em']:
                prior = priors[kind]
                p.configure(norm,B,prior,alpha=.5 if norm=='ccn' else 1.)
                logits = p.model(images)
                refined = estimate_prior(logits,B,'em')
                outputs.append(logits)
                for q in [prior,refined]:
                    outputs.append((logits.reshape(self.groups,B,-1)+
                        q.clamp_min(1e-8).log()[:,None,:]).reshape_as(logits))
        return outputs
