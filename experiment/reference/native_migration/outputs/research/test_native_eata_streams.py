"""Native EATA stream wrapper: exact outputs, updates, history and resets."""
import json
import numpy as np
import torch
from core import HERE,setup,clean_data
from gradient_reference import native
from gradient_baselines_v2 import NativeEATAStreams

def run():
    setup();records=[]
    for dataset,architecture in [('cifar10','resnet20'),('cifar10','resnet56'),('cifar100','resnet20')]:
        x,y=clean_data(dataset,train=True);wrapper=NativeEATAStreams(dataset,architecture,3)
        refs=[native('eata',dataset,architecture) for _ in range(3)];first=None
        for step,B in enumerate([64,64,40,64]):
            ids=np.concatenate([np.arange(step*70,step*70+B),np.flatnonzero(y==0)[:B],np.flatnonzero(y==1)[:B]])
            images=torch.as_tensor(np.ascontiguousarray(x[ids].transpose(0,3,1,2)),device='cuda').float()/255
            actual=wrapper.predict(images)
            if step==0:first=(images.clone(),actual.clone())
            for g,ref in enumerate(refs):
                expected=ref(images[g*B:(g+1)*B]).detach();model=wrapper.models[g]
                torch.testing.assert_close(actual[g*B:(g+1)*B],expected,rtol=0,atol=0)
                for (_,a),(_,b) in zip(model.model.named_parameters(),ref.model.named_parameters()):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
                assert model.num_samples_update_2==ref.num_samples_update_2
                if ref.current_model_probs is None:assert model.current_model_probs is None
                else:torch.testing.assert_close(model.current_model_probs,ref.current_model_probs,rtol=0,atol=0)
        wrapper.reset();torch.testing.assert_close(wrapper.predict(first[0]),first[1],rtol=0,atol=0)
        records.append({'dataset':dataset,'architecture':architecture,'native_outputs_parameters_history_exact':True,'reset_exact':True})
        print(records[-1],flush=True)
    path=HERE/'results/native_eata_stream_checks.json'
    if (HERE/'gradient_baselines_v2_config.json').exists():path=path.with_suffix('.rerun.json')
    path.write_text(json.dumps({'passed':True,'models':records},indent=2))

if __name__=='__main__':run()
