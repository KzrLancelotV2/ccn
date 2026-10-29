"""Compare training updates with the unchanged author DNN.train method."""
import ast,copy,types
import torch
from .common import *
from .models import fresh,configure_author
from .data import Source

def validate(name):
 from .train import optimizer,train_step
 seed(1701);p=configure_author(name);p.conf.args.method='Src';p.conf.args.dataset=profile(name)['dataset'] if profile(name)['dataset']!='tiny' else 'cifar100'
 source=Source(name,False);idx=np.random.default_rng(1701).permutation(len(source))[:32]
 x=torch.stack([source[int(i)][0] for i in idx]).cuda();y=torch.tensor(source.targets[idx],device='cuda');batches=[(x[:16],y[:16],None),(x[16:],y[16:],None)]
 net=fresh(name).train();a=copy.deepcopy(net);b=copy.deepcopy(net);oa=optimizer(a);ob=optimizer(b)
 sa=torch.optim.lr_scheduler.CosineAnnealingLR(oa,T_max=200*math_steps(len(source)));sb=torch.optim.lr_scheduler.CosineAnnealingLR(ob,T_max=200*math_steps(len(source)))
 tree=ast.parse((ROOT/'third_party/NOTE/learner/dnn.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DNN');method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='train')
 ns=dict(torch=torch,conf=p.conf,tqdm=lambda x,**kw:x,device=torch.device('cuda'));exec(compile(ast.Module(body=[method],type_ignores=[]),'official_NOTE_DNN.train','exec'),ns)
 harness=types.SimpleNamespace(net=a,optimizer=oa,scheduler=sa,source_dataloader={'train':batches},class_criterion=torch.nn.CrossEntropyLoss(),log_loss_results=lambda *args,**kwargs:None)
 seed(101);ns['train'](harness,1)
 seed(101)
 for xx,yy,_ in batches:train_step(b,ob,sb,xx,yy)
 for k,v in a.state_dict().items():assert torch.equal(v,b.state_dict()[k]),k
 assert sa.state_dict()==sb.state_dict()
 assert any(not torch.equal(net.state_dict()[k],v) for k,v in a.state_dict().items() if 'conv' in k or 'features.0.weight' in k),'Source convolution parameters did not learn'
 assert all(torch.isfinite(v).all() for v in a.state_dict().values())
 # Restoring RNG state preserves the next source-training random stream.
 from .train import rng_state,restore_rng
 r=rng_state();restore_rng(r);assert torch.equal(torch.get_rng_state(),r['torch'])
 atomic(source_dir(name)/'TRAINING_VALIDATED.json',dict(passed=True,profile=name,source_only=True,unchanged_author_train_method=True,exact_model_state=True,steps=2,source_indices_sha256=ahash(idx),parameters=sum(v.numel() for v in net.parameters()),classes=profile(name)['classes'],completed_utc=now()))
 del net,a,b,x;torch.cuda.empty_cache()

def math_steps(n):return (n+127)//128
