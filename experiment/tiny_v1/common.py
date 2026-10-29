import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import hashlib, json, random, datetime, ast
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms as T, models

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'tiny_v1'
CFG = json.loads((HERE/'protocol.json').read_text())
OUT = ROOT/'results/tiny_v1'
CAL = OUT/'source'
CACHE = ROOT/'data/tiny_v1_cache'
CLEAN = ROOT/'data/tiny_imagenet/tiny-imagenet-200'
CORR = ROOT/'data/tiny_imagenetc/Tiny-ImageNet-C'
CKPT = ROOT/'checkpoints/ckpt-TinyImagenet200-ResNet18.pth'

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()
def digest(a): return hashlib.sha256(np.asarray(a,dtype=np.int64).tobytes()).hexdigest()
def atomic(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.pending');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
def save_pt(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.pending');torch.save(data,tmp);tmp.replace(path)
def save_npz(path, **data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.pending')
    with tmp.open('wb') as f: np.savez_compressed(f,**data)
    tmp.replace(path)
def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)
def setup(value=1701):
    torch.set_num_threads(2);seed(value)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def stage(name, **values):
    row=dict(stage=name,updated_utc=now(),**values);atomic(OUT/'progress.json',row);print(json.dumps(row),flush=True)
def protocol_sha(): return sha(HERE/'protocol.json')
def source_load(name):
    p=CAL/(name+'.pt');x=torch.load(p,map_location='cpu',weights_only=True)
    assert x['protocol_sha256']==protocol_sha() and x['complete'],p
    return x
def source_save(name, **values): save_pt(CAL/(name+'.pt'),dict(complete=True,protocol_sha256=protocol_sha(),**values))

class Normalize(nn.Module):
    def __init__(self,model):
        super().__init__();self.model=model
        self.register_buffer('mean',torch.tensor(CFG['preprocessing']['mean']).view(1,3,1,1))
        self.register_buffer('std',torch.tensor(CFG['preprocessing']['std']).view(1,3,1,1))
    def forward(self,x): return self.model((x-self.mean)/self.std)

@lru_cache(maxsize=1)
def raw_state():
    assert sha(CKPT)==CFG['checkpoint_sha256']
    with torch.serialization.safe_globals([(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,type(np.dtype('float64')),type(np.dtype('float32'))]):
        checkpoint=torch.load(CKPT,map_location='cpu',weights_only=True)
    return {k.removeprefix('module.'):v for k,v in checkpoint['net'].items()}

def model(device='cuda:0',original=False):
    # Do not let constructor initialization perturb adapter augmentation RNG.
    with torch.random.fork_rng(devices=[]):
        if original:
            p=ROOT/'reference/tiny_resnet18_nbdt/nbdt/models/resnet.py'
            tree=ast.parse(p.read_text())
            tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('BasicBlock','ResNet')]
            scope={'torch':torch,'nn':nn,'F':F};exec(compile(tree,str(p),'exec'),scope)
            net=scope['ResNet'](scope['BasicBlock'],[2,2,2,2],num_classes=200)
            net.load_state_dict(raw_state(),strict=True)
        else:
            net=models.resnet18(num_classes=200)
            net.conv1=nn.Conv2d(3,64,3,1,1,bias=False);net.maxpool=nn.Identity()
            state={k.replace('.shortcut.','.downsample.').replace('linear.','fc.'):v for k,v in raw_state().items()}
            net.load_state_dict(state,strict=True)
        return Normalize(net).to(device).eval().requires_grad_(False)

class Images(Dataset):
    def __init__(self,path,labels): self.images=np.load(path,mmap_mode='r');self.targets=np.asarray(labels,dtype=np.int64)
    def __len__(self): return len(self.targets)
    def __getitem__(self,i): return torch.from_numpy(self.images[i].copy()).permute(2,0,1).float()/255,int(self.targets[i])
@lru_cache(maxsize=1)
def inventory(): return json.loads((OUT/'inventory.json').read_text())
def source_data(): return Images(CACHE/'train.npy',inventory()['train_labels'])
def target_data(corruption,severity): return Images(CACHE/(f'{corruption}_{severity}.npy'),inventory()['test_labels'])
def loader(data,ids=None,batch_size=64,workers=2):
    if ids is not None: data=Subset(data,np.asarray(ids).tolist())
    return DataLoader(data,batch_size=batch_size,shuffle=False,num_workers=workers,pin_memory=True)

def code_files():
    files=list(HERE.glob('*.py'))+[HERE/'protocol.json']+list((ROOT/'src').glob('*.py'))
    for base in ['tent','EATA','TRIBE','unmixtns']:
        files.extend((ROOT/'third_party'/base).rglob('*.py'))
    files.append(ROOT/'reference/tiny_resnet18_nbdt/nbdt/models/resnet.py')
    return sorted(files)
def code_hashes(): return {str(p.relative_to(ROOT)):sha(p) for p in code_files()}
def frozen():
    row=json.loads((OUT/'FROZEN.json').read_text())
    assert row['code']==code_hashes(),'Scientific code changed after freeze; stop, do not reuse silently'
    if 'checkpoint_validation_disposition_sha256' in row:
        assert row['checkpoint_validation_disposition_sha256']==sha(OUT/'checkpoint_validation_disposition.json')
    if (OUT/'execution_override.json').exists():
        assert row['execution_layout']==json.loads((OUT/'execution_override.json').read_text()),'Execution layout changed after freeze without a provenance update'
    for name,d in row['source_artifacts'].items(): assert sha(CAL/name)==d
    assert row['inventory_sha256']==sha(OUT/'inventory.json')
    assert row['cache_manifest_sha256']==sha(OUT/'cache_manifest.json')
    return row
