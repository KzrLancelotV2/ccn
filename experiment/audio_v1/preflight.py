import copy, json, torch
from audio_v1.common import *

def run():
    torch.set_num_threads(8);seed_all(1701)
    result={'splits':{}}
    for ds,fold in job_list():
        sp=prepare_splits(ds,fold);result['splits'][job_name(ds,fold)]=sp['audit']
    for ds in ['speech','urban']:
        base=audio_model(classes(ds),'cuda').eval();m=Net(base).cuda().eval()
        x,y=next(iter(loader(prepare_splits(ds,0 if ds=='speech' else 1)['roles']['train'][:4],ds,4,False,0)));x=x.cuda();y=y.cuda()
        with torch.no_grad():
            a=base(x);b=m(x);mel=m.frontend(x);c=m(mel)
        assert torch.allclose(a,b,atol=1e-5,rtol=1e-5),(ds,(a-b).abs().max())
        assert torch.equal(b,c),'Waveform/frontend entrypoint parity'
        assert mel.shape[-1]==64 and torch.isfinite(mel).all()
        m.train();m.source_training=True
        with torch.autocast('cuda',dtype=torch.bfloat16):loss=F.cross_entropy(m(x),y)
        loss.backward();assert torch.isfinite(m.head.weight.grad).all()
        result[ds]={'waveform_shape':list(x.shape),'mel_shape':list(mel.shape),'source_graph_max_error':float((a-b).abs().max()),'backward_finite':True}
        del base,m,a,b,c,x,y,mel,loss;torch.cuda.empty_cache()
    result['status']='passed';atomic_json(MAN/'preflight.json',result);print(json.dumps(result))

if __name__=='__main__':run()
