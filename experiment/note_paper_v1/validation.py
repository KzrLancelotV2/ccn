"""Replay the unchanged author NOTE class with each trained source, source data only."""
import argparse,gc,time
import torch
from .common import *
from .models import trained,adapter,configure_author
from .data import Source,rgb
from note_cifar10_v1.port import reference
from note_cifar10_v1.validate import memory_equal,state_close

def validate(name):
 setup();fp=eval_identity();model_id=source_complete(name)['model_sha256'];gpu=os.environ['CUDA_VISIBLE_DEVICES']
 path=OUT/'validation'/f'{name}__gpu{gpu}.json'
 if path.exists():
  m=json.loads(path.read_text());assert m['passed'] and m['fingerprint']==fp and m['model_sha256']==model_id;return m
 start=time.time();configure_author(name);source=Source(name,False);y=source.targets;rng=np.random.default_rng(1701)
 panels={'shuffled':rng.permutation(len(y))[:168],'concentrated':np.concatenate([np.flatnonzero(y==c)[:84] for c in [0,1]])}
 net=trained(name);net.requires_grad_(False);initial={k:v.detach().clone() for k,v in net.state_dict().items()};rows=[]
 for label,ids in panels.items():
  x=rgb(source.images,ids);seed(101);ref=reference(net,x)
  for i in range(1,len(x)+1):ref.train_online(i)
  rz=torch.cat(ref.outputs);seed(101);port=adapter(name,net,len(x));pz=torch.cat([port(x[i:i+64]) for i in range(0,len(x),64)])
  torch.testing.assert_close(pz,rz,atol=1e-4,rtol=2e-5);assert torch.equal(pz.argmax(1),rz.argmax(1));memory_equal(port.mem,ref.mem);worst=state_close(port,ref)
  assert port.seen==168 and port.updates==2 and len(port.mem.get_occupancy_per_class())==profile(name)['classes']
  seed(101);reset=adapter(name,net,len(x));qz=torch.cat([reset(x[i:i+64]) for i in range(0,len(x),64)])
  assert torch.equal(pz,qz);memory_equal(port.mem,reset.mem);state_close(port,reset)
  # Calls cross both segment and 64-observation update boundaries without resetting.
  seed(101);split=adapter(name,net,len(x));sz=torch.cat([split(x[:31]),split(x[31:95]),split(x[95:])])
  torch.testing.assert_close(pz,sz,atol=1e-4,rtol=2e-5);assert torch.equal(pz.argmax(1),sz.argmax(1));memory_equal(port.mem,split.mem);state_close(port,split)
  changed=[]
  for k,v in port.net.state_dict().items():
   if not torch.equal(v,initial[k]):changed.append(k);assert '_bn.' in k,k
  assert any(k.endswith('_bn.weight') or k.endswith('_bn.bias') for k in changed)
  rows.append(dict(panel=label,indices_sha256=ahash(ids),exact_predictions=True,exact_memory=True,exact_reset=True,split_stream=True,updates=port.updates,max_logit_error=float((pz-rz).abs().max()),max_state_error=worst))
  del ref,port,reset,split,x,pz,qz,sz,rz;gc.collect();torch.cuda.empty_cache()
 r=dict(passed=True,profile=name,source_only=True,fingerprint=fp,model_sha256=model_id,physical_gpu=gpu,unchanged_author_class=True,panels=rows,seconds=time.time()-start,completed_utc=now())
 atomic(path,r);print(json.dumps(r),flush=True);return r

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--profile',required=True);validate(p.parse_args().profile)
