"""Authors' batch-gradient Fisher estimator on 2,000 clean training images."""
import json,math
import numpy as np
import torch
from core import HERE,setup,clean_data,sha256,DOWNLOADS,prototype_path
from gradient_reference import InputNormalized,eata,fisher_path

def run():
    setup();records=[]
    for dataset,arch in [('cifar10','resnet20'),('cifar10','resnet56'),('cifar100','resnet20')]:
        path=fisher_path(dataset,arch)
        if path.exists():
            records.append({'dataset':dataset,'architecture':arch,'sha256':sha256(path)});continue
        images,labels=clean_data(dataset,train=True)
        source=torch.load(prototype_path(dataset,arch),map_location='cpu',weights_only=True)
        ids=np.asarray(source['train_indices']);K=int(labels.max()+1)
        # Same source calibration pool as CCN. No test identities or labels.
        keep=np.concatenate([ids[labels[ids]==c][:2000//K] for c in range(K)])
        np.random.default_rng(1701).shuffle(keep);assert len(keep)==2000
        model=eata.configure_model(InputNormalized(dataset,arch));fishers={};steps=math.ceil(len(keep)/64)
        for start in range(0,len(keep),64):
            x=torch.as_tensor(np.ascontiguousarray(images[keep[start:start+64]].transpose(0,3,1,2)),device='cuda').float()/255
            output=model(x);loss=torch.nn.functional.cross_entropy(output,output.detach().argmax(-1));loss.backward()
            for name,param in model.named_parameters():
                if param.grad is not None:
                    if name not in fishers:fishers[name]=[torch.zeros_like(param),param.detach().clone()]
                    fishers[name][0].add_(param.grad.detach().square()/steps)
            model.zero_grad(set_to_none=True)
        assert all(torch.isfinite(f).all() and (f>=0).all() for f,_ in fishers.values())
        torch.save({'fishers':{n:[v.cpu() for v in pair] for n,pair in fishers.items()},
                    'train_indices':keep.tolist(),'checkpoint_sha256':sha256(DOWNLOADS/f'{dataset}_{arch}.pt'),
                    'batch_size':64,'batches':steps,'source_pool_sha256':sha256(prototype_path(dataset,arch)),
                    'definition':'Mean squared minibatch pseudo-label cross-entropy gradients; authors main.py; no parameter updates.'},path)
        records.append({'dataset':dataset,'architecture':arch,'sha256':sha256(path),'images':len(keep),'batches':steps})
        print(records[-1],flush=True)
    (HERE/'results/eata_calibration.json').write_text(json.dumps({'passed':True,'models':records},indent=2))

if __name__=='__main__':run()
