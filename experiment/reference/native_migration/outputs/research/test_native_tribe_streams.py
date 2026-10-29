"""Native TRIBE concurrency preserves outputs, parameters, moments and RNG."""
import json
import numpy as np
import torch
from core import HERE,setup,clean_data
from gradient_reference import native
from gradient_baselines_v2 import NativeStreams

def run():
    setup();records=[]
    for dataset,architecture in [('cifar10','resnet20'),('cifar10','resnet56'),('cifar100','resnet20')]:
        x,y=clean_data(dataset,train=True);seeds=[101,202,303]
        wrapper=NativeStreams('tribe',dataset,architecture,seeds)
        refs=[native('tribe',dataset,architecture) for _ in seeds]
        states=[torch.Generator().manual_seed(seed).get_state() for seed in seeds];first=None;maximum=0.
        for step,B in enumerate([64,40,64]):
            ids=np.concatenate([np.arange(step*70,step*70+B),np.flatnonzero(y==0)[:B],np.flatnonzero(y==1)[:B]])
            images=torch.as_tensor(np.ascontiguousarray(x[ids].transpose(0,3,1,2)),device='cuda').float()/255
            actual=wrapper.predict(images)
            if step==0:first=(images.clone(),actual.clone())
            for g,ref in enumerate(refs):
                torch.random.set_rng_state(states[g]);expected=ref(images[g*B:(g+1)*B]).detach()
                states[g]=torch.random.get_rng_state();model=wrapper.models[g]
                maximum=max(maximum,(actual[g*B:(g+1)*B]-expected).abs().max().item())
                torch.testing.assert_close(actual[g*B:(g+1)*B],expected,rtol=0,atol=0)
                for (name,a),(other,b) in zip(model.state_dict().items(),ref.state_dict().items()):
                    assert name==other;torch.testing.assert_close(a,b,rtol=0,atol=0)
        wrapper.reset();torch.testing.assert_close(wrapper.predict(first[0]),first[1],rtol=0,atol=0)
        records.append({'dataset':dataset,'architecture':architecture,'native_outputs_parameters_moments_exact':True,
                        'reset_and_rng_exact':True,'max_output_error':maximum})
        print(records[-1],flush=True)
    path=HERE/'results/native_tribe_stream_checks.json'
    if (HERE/'gradient_baselines_v2_config.json').exists():path=path.with_suffix('.rerun.json')
    path.write_text(json.dumps({'passed':True,'models':records},indent=2))

if __name__=='__main__':run()
