"""Unmodified native algorithms in independent CUDA streams after v1 rejection."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import threading,os
import torch
from core import estimate_prior
from gradient_reference import native
from gradient_baselines import KINDS,METHODS

def configure_native_determinism():
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.use_deterministic_algorithms(True)

class NativeStreams:
    def __init__(self,kind,dataset,architecture,seeds):
        configure_native_determinism()
        self.kind=kind;self.G=len(seeds);self.seeds=seeds
        self.models=[native(kind,dataset,architecture) for _ in seeds]
        self.initial=[deepcopy(m.state_dict()) for m in self.models]
        self.optimizers=[deepcopy(m.optimizer.state_dict()) for m in self.models]
        self.streams=[torch.cuda.Stream() for _ in seeds]
        self.executor=ThreadPoolExecutor(max_workers=self.G)
        self.rng=[torch.Generator().manual_seed(seed).get_state() for seed in seeds]
        if kind=='tribe':
            lock=threading.Lock();states=self.rng
            for g,model in enumerate(self.models):
                original=model.transform
                def transform(x,original=original,g=g):
                    # The released transform draws CPU randomness. Serialize
                    # only augmentation to preserve each stream's seeded RNG.
                    with lock:
                        before=torch.random.get_rng_state()
                        try:
                            torch.random.set_rng_state(states[g]);result=original(x)
                            states[g]=torch.random.get_rng_state()
                        finally:torch.random.set_rng_state(before)
                    return result
                model.transform=transform
    @torch.no_grad()
    def reset(self):
        for g,model in enumerate(self.models):
            model.load_state_dict(self.initial[g]);model.optimizer.load_state_dict(self.optimizers[g])
            if self.kind=='eata':
                # Native EATA.reset does not reset its probability history.
                model.current_model_probs=None
                model.num_samples_update_1=0;model.num_samples_update_2=0
            model.optimizer.zero_grad(set_to_none=True)
            self.rng[g]=torch.Generator().manual_seed(self.seeds[g]).get_state()
    def predict(self,x):
        B=len(x)//self.G;assert B*self.G==len(x)
        caller=torch.cuda.current_stream()
        def execute(g):
            stream=self.streams[g]
            with torch.cuda.stream(stream):
                stream.wait_stream(caller)
                value=self.models[g](x[g*B:(g+1)*B]).detach()
                stream.synchronize()
            return value
        futures=[self.executor.submit(execute,g) for g in range(self.G)]
        outputs=[f.result() for f in futures]
        for value in outputs:value.record_stream(caller)
        return torch.cat(outputs)

class NativeEATAStreams(NativeStreams):
    def __init__(self,dataset,architecture,groups):
        super().__init__('eata',dataset,architecture,[0]*groups)

class GradientBaselinesV2:
    def __init__(self,dataset,architecture,seeds,batch_size=64):
        self.G=len(seeds)
        self.models=[NativeStreams(kind,dataset,architecture,seeds) for kind in KINDS]
    def reset(self):
        for model in self.models:model.reset()
    def predict(self,x):
        B=len(x)//self.G;outputs=[]
        for model in self.models:
            logits=model.predict(x);prior=estimate_prior(logits,B,'em')
            outputs.extend([logits,(logits.reshape(self.G,B,-1)+prior.clamp_min(1e-8).log()[:,None]).reshape_as(logits)])
        return outputs

def make_predictor(dataset,architecture,seeds,batch_size):
    return GradientBaselinesV2(dataset,architecture,seeds,batch_size)
