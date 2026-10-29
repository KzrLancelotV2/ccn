"""Pinned author IABN, PBRS, entropy loss; inference grouped only between updates."""
import ast,copy,importlib.util,sys,types
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from .common import *

def load(name,path):
 if name in sys.modules:return sys.modules[name]
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
conf=load('conf',UPSTREAM/'conf.py')
conf.args=types.SimpleNamespace(gpu_idx=0,iabn=True,iabn_k=CFG['iabn_k'],skip_thres=CFG['skip_thres'],use_learned_stats=True,bn_momentum=CFG['bn_momentum'],update_every_x=64,memory_size=64,memory_type='PBRS',epoch=1,temperature=1.0,no_adapt=False,no_optim=False,opt={'num_class':10,'batch_size':128})
iabn=load('note_author_iabn',UPSTREAM/'utils/iabn.py')
memory=load('note_author_memory',UPSTREAM/'utils/memory.py')
losses=load('note_author_losses',UPSTREAM/'utils/loss_functions.py')

def model():
 from src.models import vision_model
 net=vision_model('cifar10','resnet20','cuda')
 return iabn.convert_iabn(net)

def configure(net):
 net.requires_grad_(False)
 for m in net.modules():
  if isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d)):
   m.track_running_stats=True;m.momentum=.01;m.weight.requires_grad_(True);m.bias.requires_grad_(True)
  if isinstance(m,(iabn.InstanceAwareBatchNorm2d,iabn.InstanceAwareBatchNorm1d)):m.requires_grad_(True)

class Note:
 def __init__(self,total,net=None):
  self.net=model() if net is None else copy.deepcopy(net)
  self.optimizer=torch.optim.Adam(self.net.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
  configure(self.net);self.mem=memory.PBRS(64);self.total=total;self.seen=0;self.updates=0
 def update(self):
  self.net.train();feats,_,_=self.mem.get_memory();feats=torch.stack(feats)
  loader=DataLoader(TensorDataset(feats),batch_size=128,shuffle=True,drop_last=False,pin_memory=False)
  for (x,) in loader:
   with torch.enable_grad():
    z=self.net(x);loss=losses.HLoss(1.0)(z);self.optimizer.zero_grad();loss.backward();self.optimizer.step()
  self.updates+=1
 def __call__(self,x):
  parts=[];offset=0
  while offset<len(x):
   n=min(64-self.seen%64,len(x)-offset);batch=x[offset:offset+n]
   with torch.no_grad():
    self.net.eval();z=self.net(batch);pseudo=z.argmax(1).cpu().tolist()
    for image,c in zip(batch,pseudo):self.mem.add_instance([image.detach(),c,0,0,0]);self.seen+=1
   parts.append(z.detach());offset+=n
   if self.seen%64==0 or self.seen==self.total and self.total<=64:self.update()
  return torch.cat(parts)

class ReferenceBase:
 """Replace only DNN's dataset/checkpoint/logging plumbing for author NOTE validation."""
 def __init__(self,net,images):
  self.net=copy.deepcopy(net);self.optimizer=torch.optim.Adam(self.net.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
  self.mem=memory.PBRS(64);zeros=torch.zeros(len(images),dtype=torch.long,device=images.device)
  self.target_train_set=(images,zeros,zeros);self.outputs=[]
 def evaluation_online(self,num,condition,samples):
  self.net.eval()
  with torch.no_grad():self.outputs.append(self.net(torch.stack(samples[0])).detach())
 def log_loss_results(self,*args,**kwargs):pass

def reference(net,images):
 # Compile the unchanged author class directly; only its external DNN harness is replaced.
 path=UPSTREAM/'learner/note.py';tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NOTE')
 ns=dict(conf=conf,DNN=ReferenceBase,DataLoader=DataLoader,memory=memory,torch=torch,nn=nn,HLoss=losses.HLoss,device=torch.device('cuda'),InstanceAwareBatchNorm2d=iabn.InstanceAwareBatchNorm2d,InstanceAwareBatchNorm1d=iabn.InstanceAwareBatchNorm1d)
 exec(compile(ast.Module(body=[cls],type_ignores=[]),str(path),'exec'),ns)
 return ns['NOTE'](net,images)
