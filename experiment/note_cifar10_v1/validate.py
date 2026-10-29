"""Source-only equivalence gates against the unmodified author NOTE class."""
import subprocess,time
import torch
from .common import *
from .port import Note,model,reference,iabn

def memory_equal(a,b):
 assert a.counter==b.counter
 assert a.get_occupancy_per_class()==b.get_occupancy_per_class()
 am,bm=a.get_memory(),b.get_memory()
 assert all(int(x)==int(y) for x,y in zip(am[1],bm[1]))
 assert torch.equal(torch.stack(am[0]),torch.stack(bm[0]))

def state_close(a,b):
 worst=0.
 for k,v in a.net.state_dict().items():
  w=b.net.state_dict()[k]
  if v.is_floating_point():
   worst=max(worst,float((v-w).abs().max()))
   torch.testing.assert_close(v,w,atol=2e-5,rtol=2e-5,msg=k)
  else:assert torch.equal(v,w),k
 av,bv=list(a.optimizer.state.values()),list(b.optimizer.state.values())
 assert len(av)==len(bv)>0
 for x,y in zip(av,bv):
  for k,v in x.items():torch.testing.assert_close(v,y[k],atol=2e-6,rtol=2e-5,msg=k)
 return worst

def main():
 setup();start=time.time();seed_all(1701)
 assert subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip()==CFG['author_commit']
 assert not subprocess.check_output(['git','-C',str(UPSTREAM),'diff','--name-only'],text=True).strip()
 from src.data import cifar
 source=cifar('cifar10',True);labels=np.asarray(source.targets)
 rng=np.random.default_rng(1701);ids=rng.permutation(len(labels))[:168]
 panels={'shuffled_source':ids,'concentrated_source':np.concatenate([np.flatnonzero(labels==c)[:84] for c in [0,1]])}
 net=model();initial={k:v.detach().clone() for k,v in net.state_dict().items()};results={}
 for name,idx in panels.items():
  x=torch.from_numpy(source.data[idx].copy()).permute(0,3,1,2).float().cuda()/255
  seed_all(101);ref=reference(net,x)
  for i in range(1,len(x)+1):ref.train_online(i)
  rz=torch.cat(ref.outputs)
  seed_all(101);port=Note(len(x),net)
  pz=torch.cat([port(x[i:i+64]) for i in range(0,len(x),64)])
  torch.testing.assert_close(pz,rz,atol=1e-4,rtol=2e-5)
  assert torch.equal(pz.argmax(1),rz.argmax(1))
  assert port.updates==2 and port.seen==168
  memory_equal(port.mem,ref.mem);state_error=state_close(port,ref)
  # Reset reproduces exactly; arbitrary calls preserve the same causal update boundaries.
  seed_all(101);reset=Note(len(x),net);zz=torch.cat([reset(x[i:i+64]) for i in range(0,len(x),64)])
  assert torch.equal(pz,zz);memory_equal(port.mem,reset.mem);state_close(port,reset)
  seed_all(101);split=Note(len(x),net);sz=torch.cat([split(x[:31]),split(x[31:95]),split(x[95:])])
  torch.testing.assert_close(pz,sz,atol=1e-4,rtol=2e-5)
  assert torch.equal(pz.argmax(1),sz.argmax(1));memory_equal(port.mem,split.mem);state_close(port,split)
  changed=[]
  for k,v in port.net.state_dict().items():
   if not torch.equal(v,initial[k]):changed.append(k)
   if 'conv' in k or '.fc.' in k:assert torch.equal(v,initial[k]),k
  assert any('_bn.weight' in k or '_bn.bias' in k for k in changed)
  results[name]=dict(samples=len(x),updates=port.updates,logit_max_abs=float((pz-rz).abs().max()),state_max_abs=state_error,memory_occupancy=port.mem.get_occupancy_per_class(),changed_state_entries=len(changed),exact_argmax=True,exact_memory=True,exact_reset=True,split_stream_passed=True)
 # Official special case: streams shorter than one update interval adapt at their end.
 x=x[:40];seed_all(202);ref=reference(net,x)
 for i in range(1,41):ref.train_online(i)
 seed_all(202);port=Note(40,net);z=port(x)
 torch.testing.assert_close(z,torch.cat(ref.outputs),atol=1e-4,rtol=2e-5)
 assert port.updates==1;memory_equal(port.mem,ref.mem);state_close(port,ref)
 assert len(jobs())==684 and len({key(j) for j in jobs()})==684
 assert sum(j['corruption']!='clean' for j in jobs())==675
 r=dict(passed=True,source_only=True,author_commit=CFG['author_commit'],author_class_unmodified=True,source_indices={k:ahash(v) for k,v in panels.items()},panels=results,short_stream_passed=True,seconds=time.time()-start,torch=torch.__version__,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),completed_utc=now())
 atomic(OUT/f"preflight_gpu_{os.environ['CUDA_VISIBLE_DEVICES']}.json",r);print(json.dumps(r),flush=True)
if __name__=='__main__':main()
