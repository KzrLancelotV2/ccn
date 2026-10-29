import json,sys
import numpy as np
import torch
from .common import *
from .runner import data,cached,OLD_CFG,predict,soft_prior
from core import setup,obtain_predictor,prototype_path,estimate_prior,tensor_images,load_backbone
from balanced_warmup import BalancedWarmup

@torch.inference_mode()
def main():
    setup();torch.use_deterministic_algorithms(True);checks=[]
    for ds in CFG['datasets']:
        assert prototype_path(ds,'resnet20').exists(),'Never rebuild existing source moments'
        p=obtain_predictor(ds,'resnet20');p.model.requires_grad_(False);w=BalancedWarmup(ds,'resnet20');w.reset()
        j=next(j for j in matrix() if j['dataset']==ds and j['corruption']=='gaussian_noise' and j['regime']=='shuffled' and j['seed']==101)
        x,y,ids=data(j);a,extra,_=cached(j,ids,y);tw=OLD_CFG['warmup_temperatures'][ds+'_resnet20']
        before={n:t.clone() for n,t in p.model.state_dict().items()};warm_params={n:t.clone() for n,t in w.model.named_parameters()}
        first=[]
        for bi in range(2):
            images=tensor_images(x[ids[bi*64:(bi+1)*64]],ds);state={n:t.clone() for n,t in w.model.state_dict().items()}
            warm=w.predict(images)
            assert all(torch.equal(state[n],t) for n,t in w.model.state_dict().items()),'Preliminary prediction changed memory'
            q=estimate_prior(warm/tw,64,'em');torch.testing.assert_close(q,torch.as_tensor(a['internal_priors'][bi:bi+1],device='cuda'),rtol=2e-5,atol=2e-6)
            torch.testing.assert_close(soft_prior(warm,tw),torch.as_tensor(extra['mean_priors'][bi:bi+1],device='cuda'),rtol=2e-5,atol=2e-6)
            pred=predict(p,images,q);np.testing.assert_array_equal(pred,a['reference_ccn'][bi*64:(bi+1)*64])
            p.configure('ccn',64,q,alpha=0);zero=p.model(images);p.configure('source',64);source=p.model(images)
            torch.testing.assert_close(zero,source,rtol=2e-5,atol=2e-5)
            predict(p,images,q,'mix',.5);np.testing.assert_array_equal(predict(p,images,q),pred)
            predict(p,images,images.new_full(q.shape,1/p.nclass));np.testing.assert_array_equal(predict(p,images,q),pred)
            first.append(warm.clone());w.update(images,warm)
        w.reset();images=tensor_images(x[ids[:64]],ds);torch.testing.assert_close(w.predict(images),first[0],rtol=0,atol=0)
        tail=len(ids)%64;images=tensor_images(x[ids[-tail:]],ds);q=torch.as_tensor(a['internal_priors'][-1:],device='cuda')
        np.testing.assert_array_equal(predict(p,images,q),a['reference_ccn'][-tail:])
        assert all(torch.equal(before[n],t) for n,t in p.model.state_dict().items()),'Correction mutated model state'
        assert all(torch.equal(warm_params[n],t) for n,t in w.model.named_parameters()),'Warmup weights changed'
        for regime in ('shuffled','class_sorted'):
            for b in (16,128):
                for n in (b,len(ids)%b):
                    images=tensor_images(x[ids[:n]],ds);warm=w.predict(images);q=estimate_prior(warm/tw,n,'em')
                    p.configure('ccn',n,q,alpha=.5);assert torch.isfinite(p.model(images)).all()
        checks.append(dict(dataset=ds,main_parity_examples=128+tail,passed=True,reset=True,alpha_zero=True,branch_independence=True,mean_prior_cache=True,full_tail=True,frozen_weights=True))
        print('PREFLIGHT',ds,'passed',flush=True)
        del p,w;torch.cuda.empty_cache()
    atomic(OUT/f'preflight_gpu_{os.environ.get("CUDA_VISIBLE_DEVICES","unknown")}.json',dict(passed=True,checked_utc=now(),checks=checks))

if __name__=='__main__':main()
