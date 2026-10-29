from functools import lru_cache
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from .common import *
from src.data import cifar
from src.vision_study import evaluation_data,stream_indices

class Source(Dataset):
 def __init__(self,name,augment=True):
  p=profile(name)
  if p['dataset']=='tiny':
   inv=json.loads((ROOT/'results/tiny_v1/inventory.json').read_text());manifest=json.loads((ROOT/'results/tiny_v1/cache_manifest.json').read_text());path=ROOT/'data/tiny_v1_cache/train.npy';assert sha(path)==manifest['train']['sha256'];self.images=np.load(path,mmap_mode='r');self.targets=np.asarray(inv['train_labels'],dtype=np.int64)
  else:
   d=cifar(p['dataset'],True);self.images=d.data;self.targets=np.asarray(d.targets,dtype=np.int64)
  self.transform=T.Compose([T.RandomCrop(p['size'],padding=p['size']//8),T.RandomHorizontalFlip()]) if augment else None
  assert self.images.shape==(len(self.targets),p['size'],p['size'],3) and len(np.unique(self.targets))==p['classes']
 def __len__(self):return len(self.targets)
 def __getitem__(self,i):
  x=torch.from_numpy(np.array(self.images[i],copy=True)).permute(2,0,1).float()/255
  return (self.transform(x) if self.transform else x),int(self.targets[i])

@lru_cache(maxsize=1)
def target(name,corruption,severity):
 p=profile(name)
 if p['dataset']!='tiny':
  d,y,base=evaluation_data(p['dataset'],corruption,1 if corruption=='clean' else severity);return d.images,y,base
 if corruption=='clean':
  folder=ROOT/'results/paper_followup_v1/clean';m=json.loads((folder/'cohort.json').read_text());assert m['labels_source_sha256']==sha(folder/'labels_and_source.npz')
  assert m['cache_sha256']==sha(folder/'official_val.npy')
  with np.load(folder/'labels_and_source.npz',allow_pickle=False) as z:y=z['labels'].copy()
  return np.load(folder/'official_val.npy',mmap_mode='r'),y,np.arange(len(y),dtype=np.int64)
 inv=json.loads((ROOT/'results/tiny_v1/inventory.json').read_text());y=np.asarray(inv['test_labels'],dtype=np.int64)
 name=f'{corruption}_{severity}';path=ROOT/f'data/tiny_v1_cache/{name}.npy';manifest=json.loads((ROOT/'results/tiny_v1/cache_manifest.json').read_text());assert sha(path)==manifest[name]['sha256']
 return np.load(path,mmap_mode='r'),y,np.arange(len(y),dtype=np.int64)

def ordered(name,c,v,r,s):
 x,y,base=target(name,c,v)
 if r.startswith('dirichlet_'):
  from cifar_focused_v1.common import correlated_order
  ids=correlated_order(y,base,s,float(r.split('_')[1]))
 else:ids=stream_indices(y,base,r,s)
 return x,y,ids

def rgb(images,ids,device='cuda'):return torch.from_numpy(np.array(images[ids],copy=True)).permute(0,3,1,2).float().to(device)/255
