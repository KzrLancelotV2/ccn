import os, json, hashlib, random, math, time, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from src.models import ROOT, audio_model
from src.data import speech_manifest, require_asset

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/'protocol.json').read_text())
OUT = ROOT/'results/audio_v1'
MAN = ROOT/'manifests/audio_v1'
CKPT = ROOT/'checkpoints/audio_v1'

def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(value,indent=2,allow_nan=False)); tmp.replace(path)

def atomic_torch(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(value,tmp); tmp.replace(path)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def job_name(dataset, fold=0):return dataset if dataset=='speech' else f'urban_fold{fold:02d}'
def classes(dataset):return 35 if dataset=='speech' else 10
def samples(dataset):return 32000 if dataset=='speech' else 128000
def job_list():return [('speech',0)]+[('urban',k) for k in range(1,11)]

def urban_manifest():
    # The distributed metadata has five fsIDs spanning folds/classes. Keep all
    # official test clips, and purge their sibling recordings from source roles.
    # The frozen vision loader's stronger assertion cannot be used unchanged.
    import csv
    require_asset('urbansound8k');base=ROOT/'data/urbansound8k/UrbanSound8K';rows=[]
    with (base/'metadata/UrbanSound8K.csv').open() as f:
        for r in csv.DictReader(f):
            p=base/'audio'/('fold'+r['fold'])/r['slice_file_name'];assert p.is_file()
            rows.append(dict(path=str(p),fold=int(r['fold']),label=int(r['classID']),class_name=r['class'],recording=r['fsID']))
    assert len(rows)==8732;return rows

def prepare_splits(dataset,fold=0):
    path=MAN/(job_name(dataset,fold)+'_split.json')
    if path.exists():return json.loads(path.read_text())
    rows=list(speech_manifest() if dataset=='speech' else urban_manifest())
    # The manifests return a list of per-file dictionaries. Group IDs, not clips,
    # determine source roles; official evaluation groups never enter calibration.
    if dataset=='speech':
        test=[r for r in rows if r['split']=='test']; val=[r for r in rows if r['split']=='validation']; pool=[r for r in rows if r['split']=='train']; key='speaker'
    else:
        vf=fold%10+1;test=[r for r in rows if r['fold']==fold];testgroups={r['recording'] for r in test}
        val=[r for r in rows if r['fold']==vf and r['recording'] not in testgroups];valgroups={r['recording'] for r in val}
        pool=[r for r in rows if r['fold'] not in (fold,vf) and r['recording'] not in testgroups|valgroups];key='recording'
    groups={}
    for r in pool:groups.setdefault(str(r[key]),[]).append(r)
    roles={s:[] for s in ['train','moments','temperature_fit','temperature_check']}
    if dataset=='speech':
        for g,items in groups.items():
            u=int(hashlib.sha256(f'1701/{g}'.encode()).hexdigest()[:12],16)/16**12
            role='train' if u<.70 else 'moments' if u<.85 else 'temperature_fit' if u<.925 else 'temperature_check'
            roles[role].extend(items)
    else:
        # Stratify recording groups by first label; a few multi-class recordings
        # remain indivisible. All roles' actual class coverage is audited below.
        for c in range(classes(dataset)):
            ids=sorted([g for g,rr in groups.items() if rr[0]['label']==c],key=lambda g:hashlib.sha256(f'1701/{g}'.encode()).hexdigest())
            n=len(ids); assert n>=8,(c,n)
            a=max(1,round(n*.15)); b=max(1,round(n*.075)); d=max(1,round(n*.075))
            for role,gg in [('moments',ids[:a]),('temperature_fit',ids[a:a+b]),('temperature_check',ids[a+b:a+b+d]),('train',ids[a+b+d:])]:
                for g in gg:roles[role].extend(groups[g])
    roles.update(validation=val,test=test)
    seen=set()
    audit={}
    for role,rr in roles.items():
        rr.sort(key=lambda r:r['path'])
        ids={str(r[key]) for r in rr}
        assert not seen.intersection(ids),(dataset,fold,role,'group leakage')
        seen.update(ids)
        counts=np.bincount([r['label'] for r in rr],minlength=classes(dataset)).tolist()
        assert min(counts)>0,(dataset,fold,role,counts)
        audit[role]={'examples':len(rr),'groups':len(ids),'class_counts':counts}
    assigned={r['path'] for rr in roles.values() for r in rr}
    result={'dataset':dataset,'fold':fold,'group_key':key,'audit':audit,'roles':roles,'excluded_cross_fold_recording_siblings':[r for r in rows if r['path'] not in assigned],'protocol_sha256':digest(HERE/'protocol.json')}
    atomic_json(path,result);return result

def read_wave(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    y,sr=sf.read(path,dtype='float32',always_2d=True);y=y.mean(axis=1)
    if sr!=32000:
        g=math.gcd(sr,32000);y=resample_poly(y,32000//g,sr//g).astype(np.float32)
    if not np.isfinite(y).all():raise ValueError(f'Nonfinite waveform {path}')
    return y

def pad_wave(y,n):
    if len(y)>n:
        a=(len(y)-n)//2;y=y[a:a+n]
    if len(y)<n:
        extra=n-len(y);y=np.pad(y,(extra//2,extra-extra//2))
    return np.asarray(y,dtype=np.float32)

class Waves(Dataset):
    def __init__(self,rows,dataset):self.rows=rows;self.dataset=dataset;self.n=samples(dataset)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        import soundfile as sf
        import torchaudio
        r=self.rows[i];sr=16000 if self.dataset=='speech' else 44100
        z,rate=sf.read(r['path'],dtype='float32',always_2d=True);z=torch.from_numpy(z.mean(1))[None]
        if rate!=sr:z=torchaudio.functional.resample(z,rate,sr)
        z=torch.from_numpy(pad_wave(z[0].numpy(),sr*(1 if self.dataset=='speech' else 4)))[None]
        z=torchaudio.functional.resample(z,sr,32000)[0]
        assert torch.isfinite(z).all() and len(z)==self.n
        return z,r['label']

def loader(rows,dataset,batch=64,shuffle=False,workers=8):
    return DataLoader(Waves(rows,dataset),batch_size=batch,shuffle=shuffle,num_workers=workers,pin_memory=True,persistent_workers=workers>0)

class Net(nn.Module):
    """Exact PANNs evaluation graph, with explicit source-only stochastic layers.

    Calling train() for TENT/TRIBE never turns on hidden PANNs SpecAugment or
    dropout. These are enabled only by the supervised source trainer.
    The 4-D entry point accepts the exact frontend's float32 log-mel features.
    """
    def __init__(self,base):
        super().__init__();self.backbone=base.backbone;self.head=base.head;self.source_training=False
    def frontend(self,x):return self.backbone.logmel_extractor(self.backbone.spectrogram_extractor(x))
    def forward(self,x):
        b=self.backbone; stoch=self.training and self.source_training
        if x.ndim==2:
            with torch.autocast(device_type=x.device.type,enabled=False):x=self.frontend(x.float())
        assert x.ndim==4 and x.shape[-1]==64,x.shape
        x=b.bn0(x.transpose(1,3)).transpose(1,3)
        if stoch:x=b.spec_augmenter(x)
        for k in range(1,7):
            x=getattr(b,f'conv_block{k}')(x,pool_size=(2,2) if k<6 else (1,1),pool_type='avg')
            x=F.dropout(x,p=.2,training=stoch)
        x=x.mean(3);x=x.max(2).values+x.mean(2)
        x=F.dropout(x,p=.5,training=stoch);x=F.relu_(b.fc1(x));x=F.dropout(x,p=.5,training=stoch)
        return self.head(x)

_MODEL_CACHE={}
def new_model(dataset,device='cuda',checkpoint=None):
    # A process uses one immutable completed source checkpoint. Retain a CPU
    # template so every stream resets identically without rereading 300 MB.
    key=(dataset,str(checkpoint))
    if key not in _MODEL_CACHE:
        m=Net(audio_model(classes(dataset)))
        if checkpoint is not None:
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)
            m.load_state_dict(state['model'],strict=True)
        _MODEL_CACHE[key]=m.eval()
    return copy.deepcopy(_MODEL_CACHE[key]).to(device).eval()

@torch.no_grad()
def evaluate(model,dl):
    model.eval();loss=correct=n=0
    for x,y in dl:
        x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x)
        loss+=F.cross_entropy(z.float(),y,reduction='sum').item();correct+=(z.argmax(1)==y).sum().item();n+=len(y)
    return {'loss':loss/n,'accuracy':correct/n,'n':n}
