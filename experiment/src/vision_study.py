"""Versioned stream construction, data loading and predictor factory."""
import hashlib,json,gzip
from functools import lru_cache
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets,transforms as T
from .models import ROOT,vision_model
from .data import cifar,cifar_heldout_ids,require_asset
from .normalization import MomentPredictor,estimate_prior,output_em
from .baselines import build_cifar
from .ttn import load_ttn
CONFIG=ROOT/'configs/vision_v1.json'

def protocol():return json.loads(CONFIG.read_text())
def reused_results():
 path=ROOT/'manifests/legacy_results.json.gz'
 if not path.exists():return {}
 with gzip.open(path,'rt',encoding='utf-8') as f:rows=json.load(f)['rows']
 return {key(r['job']):r for r in rows}
def key(job):return '__'.join(str(job[k]) for k in ('dataset','architecture','method','corruption','severity','regime','seed'))
def fingerprint():
 h=hashlib.sha256()
 for p in [CONFIG]+sorted((ROOT/'src').glob('*.py'))+[ROOT/'scripts/run_vision.py']:
  h.update(p.name.encode());h.update(p.read_bytes())
 return h.hexdigest()

def stream_indices(labels,base,regime,seed):
 rng=np.random.default_rng(seed)
 if regime=='class_sorted':
  return np.concatenate([rng.permutation(base[labels[base]==c]) for c in rng.permutation(int(labels.max()+1))])
 ids=rng.permutation(base)
 if regime=='moderate':
  classes=np.unique(labels[base]);ranks=rng.permutation(classes)
  cap=min(int((labels[base]==c).sum()) for c in classes)
  selected=[]
  for rank,c in enumerate(ranks):
   count=max(1,int(np.floor(cap*5**(-rank/(len(classes)-1)))))
   selected.extend(ids[labels[ids]==c][:count])
  return rng.permutation(np.asarray(selected,dtype=np.int64))
 if regime!='shuffled':raise ValueError(regime)
 return ids

class ArrayImages(Dataset):
 def __init__(self,images,labels):self.images=images;self.targets=labels
 def __len__(self):return len(self.targets)
 def __getitem__(self,i):
  x=torch.from_numpy(np.array(self.images[i],copy=True)).permute(2,0,1).float().div_(255)
  return x,int(self.targets[i])

@lru_cache(maxsize=1)
def evaluation_data(dataset,corruption,severity):
 if dataset.startswith('cifar'):
  clean=cifar(dataset,False);labels=np.asarray(clean.targets)
  if corruption=='clean':images=clean.data
  else:
   require_asset(dataset+'c');folder=ROOT/'data'/(dataset+'c')/('CIFAR-10-C' if dataset=='cifar10' else 'CIFAR-100-C')
   full=np.load(folder/(corruption+'.npy'),mmap_mode='r',allow_pickle=False)
   assert full.shape==(50000,32,32,3)
   images=full[(severity-1)*10000:severity*10000]
   cy=np.load(folder/'labels.npy',allow_pickle=False)
   if len(cy)==50000:cy=cy[(severity-1)*10000:severity*10000]
   if not np.array_equal(cy,labels):raise ValueError('CIFAR identity mismatch')
  return ArrayImages(images,labels),labels,cifar_heldout_ids(labels)[1]
 require_asset('imagenet')
 # V2 weights' deterministic 232-resize/224-crop is used for every method.
 transform=T.Compose([T.Resize(232),T.CenterCrop(224),T.ToTensor()])
 folder=ROOT/'data/imagenet/val' if corruption=='clean' else ROOT/'data/imagenetc'/corruption/str(severity)
 data=datasets.ImageFolder(str(folder),transform=transform)
 clean=datasets.ImageFolder(str(ROOT/'data/imagenet/val'))
 if data.classes!=clean.classes or len(data)!=50000:raise ValueError('ImageNet classes/count mismatch')
 from pathlib import Path
 a=[(Path(p).name,y) for p,y in data.samples];b=[(Path(p).name,y) for p,y in clean.samples]
 if a!=b:raise ValueError('ImageNet-C validation identity/label mismatch')
 labels=np.asarray(data.targets);return data,labels,np.arange(50000)

def make_predictor(job,device):
 dataset=job['dataset'];arch=job['architecture'];method=job['method']
 model=vision_model(dataset,arch,device);cal=ROOT/'checkpoints/calibration';name=dataset+'_'+arch
 calibration_name=name+'_legacy' if dataset.startswith('cifar') else name
 if method in ('hybrid_ttn','ccn','attribution'):
  state=torch.load(cal/(calibration_name+'_moments.pt'),map_location='cpu',weights_only=True)
  p=MomentPredictor(model,state['moments'],{'cifar10':10,'cifar100':100,'imagenet':1000}[dataset])
  if method=='attribution':
   @torch.inference_mode()
   def attribution(x):
    p.configure('hybrid',x.new_full((p.classes,),1/p.classes));warm=p.model(x);prior=estimate_prior(warm)
    a=p(x,'hybrid',False,prior);b=p(x,'ccn',False,prior)
    return {'hybrid_em_none':a,'ccn_em_none':b,'hybrid_em_fixed':output_em(a,prior=prior),'ccn_em_fixed':output_em(b,prior=prior)}
   return attribution
  return lambda x:p(x,'hybrid' if method=='hybrid_ttn' else 'ccn',False)
 if method=='ttn':return load_ttn(model,cal/(name+'_ttn.pt'))
 fishers=None
 if method=='eata':fishers=torch.load(cal/(calibration_name+'_fisher.pt'),map_location=device,weights_only=True)['fishers']
 torch.manual_seed(job.get('seed',1701));np.random.seed(job.get('seed',1701))
 predictor=build_cifar(method,model,dataset,fishers,64)
 torch.manual_seed(job.get('seed',1701));np.random.seed(job.get('seed',1701))
 return predictor
