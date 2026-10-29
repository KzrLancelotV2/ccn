import argparse,os,sys,json
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from torch.nn import functional as F
from src.models import ROOT,vision_model
from src.ttn import TTNBatchNorm,load_ttn
from src.data import cifar,cifar_heldout_ids
from src.vision_study import protocol,stream_indices,fingerprint,reused_results
from run_vision import evaluate
p=argparse.ArgumentParser();p.add_argument('--dataset',default='cifar10');args=p.parse_args()
torch.set_num_threads(2);torch.manual_seed(31);np.random.seed(31)
torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
bn=torch.nn.BatchNorm2d(5).eval();bn.running_mean.copy_(torch.randn(5));bn.running_var.copy_(torch.rand(5)+.2)
x=torch.randn(7,5,4,4);layer=TTNBatchNorm(bn,torch.zeros(5))
torch.testing.assert_close(layer(x),bn(x),rtol=1e-5,atol=1e-6)
with torch.no_grad():layer.alpha.fill_(1)
torch.testing.assert_close(layer(x),F.batch_norm(x,None,None,bn.weight,bn.bias,True,0,bn.eps),rtol=1e-5,atol=1e-6)
with torch.no_grad():layer.alpha.fill_(.37)
layer(x).square().mean().backward();assert torch.isfinite(layer.alpha.grad).all() and layer.alpha.grad.abs().sum()>0
labels=np.repeat(np.arange(10),1000);base=cifar_heldout_ids(labels)[1]
for regime in protocol()['regimes']:
 a=stream_indices(labels,base,regime,101);b=stream_indices(labels,base,regime,101)
 assert np.array_equal(a,b) and len(np.unique(a))==len(a) and set(a)<=set(base)
 if regime=='moderate':assert np.bincount(labels[a]).max()/np.bincount(labels[a]).min()<=5.01
arch='resnet50' if args.dataset=='imagenet' else 'resnet20'
if args.dataset.startswith('cifar'):
 import hashlib
 clean=cifar(args.dataset,False);labels=np.asarray(clean.targets);base=cifar_heldout_ids(labels)[1]
 hashes={(regime,seed):hashlib.sha256(stream_indices(labels,base,regime,seed).astype(np.int64).tobytes()).hexdigest() for regime in ('shuffled','class_sorted') for seed in (101,202,303)}
 for row in reused_results().values():
  j=row['job']
  if j['dataset']==args.dataset:assert row['stream_sha256']==hashes[(j['regime'],j['seed'])],j
checks=[]
from execution_scope import method_enabled
for method in protocol()['methods']+['attribution']:
 if not method_enabled(method):continue
 job=dict(dataset=args.dataset,architecture=arch,method=method,corruption='clean',severity=1,regime='class_sorted',seed=101)
 if method=='ttn' and args.dataset!='imagenet' and not (ROOT/'checkpoints/calibration'/f'{args.dataset}_{arch}_ttn.pt').exists():
  path=ROOT/'checkpoints/calibration/cifar10_resnet20_ttn_SMOKE.pt'
  model=load_ttn(vision_model('cifar10','resnet20','cuda:0'),path)
  data=cifar('cifar10',False);images=torch.stack([data[i][0] for i in range(66)]).cuda()
  with torch.no_grad():
   for v in (images[:64],images[64:]):assert torch.isfinite(model(v)).all()
  del model;torch.cuda.empty_cache();checks.append('ttn_smoke_full_and_tail');continue
 row=evaluate(job,'cuda:0',66,'validation_'+args.dataset+'_'+fingerprint()[:12])
 assert row['samples']==66 and not row['complete_condition'];checks.append(method+'_full_and_tail')
state=dict(passed=True,dataset=args.dataset,checks=checks,ttn_endpoints_and_gradient=True,stream_checks=True,diagnostic_only=True)
(ROOT/'manifests'/('validation_'+args.dataset+'.json')).write_text(json.dumps(state,indent=2))
print('VISION_VALIDATION_PASSED',args.dataset,flush=True)
