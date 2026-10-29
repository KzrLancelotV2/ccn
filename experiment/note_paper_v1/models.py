import torch
from torch import nn
from .common import *
from note_cifar10_v1 import port
from src.models import NormalizeInput,module_from_file

def configure_author(name):
 port.conf.args.opt['num_class']=profile(name)['classes'];port.conf.args.opt['batch_size']=128
 return port

class TinyNormalize(nn.Module):
 def __init__(self,network):
  super().__init__();self.network=network
  self.register_buffer('mean',torch.tensor([.4802,.4481,.3975])[None,:,None,None]);self.register_buffer('std',torch.tensor([.2302,.2265,.2262])[None,:,None,None])
 def forward(self,x):return self.network((x-self.mean)/self.std)

def fresh(name,device='cuda',iabn=True):
 p=profile(name);configure_author(name)
 if p['architecture']=='resnet20':
  m=module_from_file('note_paper_cifar_resnet',ROOT/'third_party/pytorch-cifar-models/pytorch_cifar_models/resnet.py');net=getattr(m,p['dataset']+'_resnet20')(pretrained=False);net=NormalizeInput(net,p['dataset'])
 elif p['architecture']=='vgg16_bn':
  m=module_from_file('note_paper_cifar_vgg',ROOT/'third_party/pytorch-cifar-models/pytorch_cifar_models/vgg.py');net=NormalizeInput(m.cifar10_vgg16_bn(pretrained=False),'cifar10')
 else:
  from torchvision.models import resnet18
  net=resnet18(num_classes=200);net.conv1=nn.Conv2d(3,64,3,1,1,bias=False);net.maxpool=nn.Identity();net=TinyNormalize(net)
 if iabn:net=port.iabn.convert_iabn(net)
 return net.to(device)

def trained(name,device='cuda'):
 source_complete(name);net=fresh(name,device);net.load_state_dict(torch.load(source_dir(name)/'model.pt',map_location=device,weights_only=True),strict=True);return net.eval()

def adapter(name,net,total):
 configure_author(name);return port.Note(total,net)
