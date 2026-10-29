"""Source-only, random-weight end-to-end smoke test; no experiment result."""
import ast,gc,time
import torch
from .common import *
from .models import fresh,adapter,configure_author
from .data import Source,rgb
from . import runner
from note_cifar10_v1 import port
from note_cifar10_v1.validate import memory_equal,state_close

def main():
 setup();rows=[]
 for name in CFG['profiles']:
  started=time.time();configure_author(name);seed(1701);net=fresh(name,'cpu').eval();source=Source(name,False);ids=np.arange(168);images=np.array(source.images[ids],copy=True);y=source.targets[ids];x=rgb(images,ids,'cpu')
  # Execute the unchanged author class, with CPU device and the existing test harness.
  tree=ast.parse((ROOT/'third_party/NOTE/learner/note.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NOTE')
  ns=dict(conf=port.conf,DNN=port.ReferenceBase,DataLoader=port.DataLoader,memory=port.memory,torch=torch,nn=port.nn,HLoss=port.losses.HLoss,device=torch.device('cpu'),InstanceAwareBatchNorm2d=port.iabn.InstanceAwareBatchNorm2d,InstanceAwareBatchNorm1d=port.iabn.InstanceAwareBatchNorm1d)
  exec(compile(ast.Module(body=[cls],type_ignores=[]),'official_NOTE_cpu_smoke','exec'),ns)
  seed(101);ref=ns['NOTE'](net,x)
  for i in range(1,169):ref.train_online(i)
  rz=torch.cat(ref.outputs)
  seed(101);a=adapter(name,net,168)
  runner.ordered=lambda *args:(images,y,ids)
  runner.rgb=lambda im,ix:rgb(im,ix,'cpu')
  runner.baseline=lambda j:[]
  runner.match_other_stream=lambda *args:None
  j=dict(phase='main',profile=name,corruption='source_only_smoke',severity=0,regime='shuffled',seed=101)
  arrays,m=runner.predict_segment(j,j['corruption'],net,a)
  torch.testing.assert_close(torch.from_numpy(arrays['note_logits']),rz,atol=1e-4,rtol=2e-5)
  assert np.array_equal(arrays['note'],rz.argmax(1).numpy());memory_equal(a.mem,ref.mem);err=state_close(a,ref)
  assert a.updates==2 and a.seen==168 and m['updates_after']==2
  rows.append(dict(profile=name,passed=True,source_only=True,random_weights=True,exact_author_predictions=True,exact_memory=True,max_state_error=err,samples=168,seconds=time.time()-started));print(json.dumps(rows[-1]),flush=True)
  del a,ref,net,x,arrays;gc.collect()
 atomic(OUT/'CPU_EVAL_SMOKE.json',dict(passed=True,source_only=True,random_weights=True,panels=rows,completed_utc=now()))

if __name__=='__main__':main()
