"""Research implementation: class-composition-corrected normalization (CCN).

The inference API takes images and a method configuration, never test labels.
Independent batches may be packed along the GPU batch axis; each normalization
group and estimated prior remain isolated. All methods are stateless across calls.
"""
from pathlib import Path
import hashlib, json, pickle, platform, sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from vendor import resnet

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / 'work' / 'data'
DOWNLOADS = ROOT / 'work' / 'downloads'
NORMALIZATION = {
    'cifar10': ([.4914,.4822,.4465],[.2023,.1994,.2010]),
    'cifar100': ([.5070,.4865,.4409],[.2673,.2564,.2761]),
}
STANDARD = ['gaussian_noise','shot_noise','impulse_noise','defocus_blur',
 'glass_blur','motion_blur','zoom_blur','snow','frost','fog','brightness',
 'contrast','elastic_transform','pixelate','jpeg_compression']
DEVELOPMENT = ['speckle_noise','gaussian_blur','spatter','saturate']

def setup(seed=0):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requires the local CUDA GPU.')

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def clean_data(dataset, train=False):
    # These standard CIFAR pickle files are loaded only after archive verification.
    stamp = DATA / f'{dataset}.extracted.json'
    if not stamp.exists(): raise FileNotFoundError(f'Unverified/missing dataset: {stamp}')
    if dataset=='cifar10':
        paths=[DATA/'cifar-10-batches-py'/f'data_batch_{i}' for i in range(1,6)] if train else [DATA/'cifar-10-batches-py'/'test_batch']
        label_key='labels'
    else:
        paths=[DATA/'cifar-100-python'/('train' if train else 'test')]
        label_key='fine_labels'
    xs, ys=[],[]
    for path in paths:
        with path.open('rb') as f: d=pickle.load(f,encoding='latin1')
        xs.append(d['data'].reshape(-1,3,32,32).transpose(0,2,3,1))
        ys.extend(d[label_key])
    return np.concatenate(xs),np.array(ys,dtype=np.int64)

def corrupt_data(dataset, name, severity):
    if name=='clean': return clean_data(dataset)
    folder = DATA / ('CIFAR-10-C' if dataset=='cifar10' else 'CIFAR-100-C')
    if not (DATA / f'{dataset}c.extracted.json').exists():
        raise FileNotFoundError(f'Unverified/missing corruption dataset: {folder}')
    x=np.load(folder/f'{name}.npy',mmap_mode='r',allow_pickle=False)
    y=np.asarray(np.load(folder/'labels.npy',allow_pickle=False),dtype=np.int64)
    lo=(severity-1)*10000; hi=severity*10000
    assert x.shape==(50000,32,32,3) and x.dtype==np.uint8
    return x[lo:hi], y[lo:hi] if len(y)==50000 else y

def partitions(y, dev_per_class=100):
    # CIFAR-100 has 100 test images/class: use 10% for development there too.
    nclass=int(y.max()+1)
    ndev=dev_per_class if nclass==10 else dev_per_class//10
    rng=np.random.default_rng(20261023)
    dev=[]; test=[]
    for c in range(nclass):
        ids=rng.permutation(np.flatnonzero(y==c))
        dev.extend(ids[:ndev]); test.extend(ids[ndev:])
    return np.sort(dev),np.sort(test)

def tensor_images(x, dataset, device='cuda'):
    t=torch.as_tensor(np.ascontiguousarray(x.transpose(0,3,1,2)),device=device).float().div_(255)
    mean,std=NORMALIZATION[dataset]
    return (t-t.new_tensor(mean)[None,:,None,None])/t.new_tensor(std)[None,:,None,None]

def load_backbone(dataset, architecture):
    name=f'{dataset}_{architecture}'
    path=DOWNLOADS/f'{name}.pt'
    if not path.with_suffix('.pt.verified.json').exists():
        raise FileNotFoundError(f'Unverified checkpoint: {path}')
    model=getattr(resnet,name)(pretrained=False)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return model.cuda().eval()

def corrected_moments(mt,vt,mp,vp,ms,vs):
    """Exact population correction under a positive affine channel shift."""
    a=(vt.clamp_min(1e-8)/vp.clamp_min(1e-8)).sqrt()
    return mt+a*(ms-mp),a.square()*vs

def estimate_prior(logits,B,kind='soft',iterations=10):
    """Class prior from predictions; EM assumes invariant class-conditionals.

    Symmetric MAP smoothing adds one total pseudo-observation. No labels used.
    """
    K=logits.shape[-1]; G=len(logits)//B
    if kind.endswith('hard'):
        return F.one_hot(logits.argmax(-1),K).float().reshape(G,B,K).mean(1)
    p=logits.softmax(-1).reshape(G,B,K)
    if not kind.endswith('em'):return p.mean(1)
    prior=p.new_full((G,K),1/K)
    for _ in range(iterations):
        r=p*prior[:,None,:]
        r=r/r.sum(-1,keepdim=True).clamp_min(1e-30)
        prior=(r.sum(1)+1/K)/(B+1)
    return prior

class AdaptiveBN(nn.Module):
    def __init__(self,bn,name,depth,total,prototypes):
        super().__init__()
        for k in ['weight','bias','running_mean','running_var']:
            self.register_buffer(k,getattr(bn,k).detach().clone())
        self.eps=bn.eps; self.name=name; self.depth=depth; self.total=total
        p=prototypes[name]
        self.register_buffer('class_mean',p['mean'].to(self.weight))
        self.register_buffer('class_second',p['second'].to(self.weight))
        class_var=(self.class_second-self.class_mean.square()).clamp_min(1e-8)
        scores=(self.class_mean-self.running_mean).square()+(class_var.sqrt()-self.running_var.sqrt()).square()
        self.register_buffer('scores',scores)
        self.mode='source'; self.alpha=1.; self.group_size=1; self.prior=None
        self.depth_limit=1.; self.mean_only=False

    def forward(self,x):
        if self.mode=='source' or self.depth/self.total>self.depth_limit:
            return F.batch_norm(x,self.running_mean,self.running_var,self.weight,self.bias,False,0.,self.eps)
        B=self.group_size; G=x.shape[0]//B
        assert x.shape[0]%B==0
        z=x.reshape(G,B,*x.shape[1:])
        vt,mt=torch.var_mean(z,dim=(1,3,4),correction=0)
        ms=self.running_mean[None]; vs=self.running_var[None]
        if self.mode=='batch':
            m,v=mt,vt
        elif self.mode=='mix':
            m=(1-self.alpha)*ms+self.alpha*mt
            v=(1-self.alpha)*vs+self.alpha*vt
        elif self.mode=='hybrid':
            scores=self.prior@self.scores
            # Algorithm 2: freeze the top k/K fraction most label-sensitive.
            freeze=int(np.ceil(self.depth/self.total*x.shape[1]))
            mask=torch.ones_like(scores)
            if freeze:
                mask.scatter_(1,scores.topk(freeze,dim=1).indices,0.)
            m=mask*mt+(1-mask)*ms
            v=mask*vt+(1-mask)*vs
        elif self.mode=='ccn':
            mp=self.prior@self.class_mean
            vp=(self.prior@self.class_second-mp.square()).clamp_min(1e-8)
            if self.mean_only:
                mc=ms+mt-mp; vc=vs.expand_as(vt)
            else:
                mc,vc=corrected_moments(mt,vt,mp,vp,ms,vs)
            m=(1-self.alpha)*ms+self.alpha*mc
            v=(1-self.alpha)*vs+self.alpha*vc
        else: raise ValueError(self.mode)
        scale=self.weight[None]*torch.rsqrt(v.clamp_min(0)+self.eps)
        offset=self.bias[None]-m*scale
        return (z*scale[:,None,:,None,None]+offset[:,None,:,None,None]).reshape_as(x)

class Predictor:
    def __init__(self,model,prototypes):
        self.model=model
        self.nclass=model.fc.out_features
        original=[(name,m) for name,m in model.named_modules() if isinstance(m,nn.BatchNorm2d)]
        self.layers=[]
        for i,(name,bn) in enumerate(original,1):
            layer=AdaptiveBN(bn,name,i,len(original),prototypes)
            parent_name,_,leaf=name.rpartition('.')
            parent=model.get_submodule(parent_name) if parent_name else model
            setattr(parent,leaf,layer); self.layers.append(layer)

    def configure(self,mode,B,prior=None,alpha=1.,depth_limit=1.,mean_only=False):
        for layer in self.layers:
            layer.mode=mode; layer.group_size=B; layer.prior=prior
            layer.alpha=alpha; layer.depth_limit=depth_limit; layer.mean_only=mean_only

    @torch.inference_mode()
    def predict(self,x,B,method,oracle_prior=None):
        # Oracle is a diagnostic-only explicit argument. Deployable call sites omit it.
        G=len(x)//B
        assert len(x)%B==0
        uniform=x.new_full((G,self.nclass),1/self.nclass)
        kind=method['kind']
        alpha=method.get('alpha',1.)
        depth=method.get('depth_limit',1.)
        if kind in ('source','batch','mix'):
            self.configure(kind,B,alpha=alpha,depth_limit=depth)
            return self.model(x)
        if kind=='hybrid_uniform':
            self.configure('hybrid',B,uniform)
            return self.model(x)
        if kind=='hybrid':
            self.configure('hybrid',B,uniform)
            initial=self.model(x)
            prior=F.one_hot(initial.argmax(-1),self.nclass).float().reshape(G,B,-1).mean(1)
            self.configure('hybrid',B,prior)
            return self.model(x)
        if kind=='prior_logits':
            base=method.get('base','source')
            cfg={'kind':'batch','depth_limit':1/3} if base=='early' else {'kind':base}
            logits=self.predict(x,B,cfg)
            prior=estimate_prior(logits,B,method.get('prior','em'))
            adjustment=prior.clamp_min(1e-8).log()*method.get('strength',1.)
            return (logits.reshape(G,B,-1)+adjustment[:,None,:]).reshape_as(logits)
        if kind=='ccn':
            prior_kind=method.get('prior','source_soft')
            if prior_kind=='oracle':
                if oracle_prior is None: raise ValueError('Oracle diagnostic requires an explicit prior')
                prior=oracle_prior
            elif prior_kind=='uniform': prior=uniform
            else:
                first=method.get('first_pass','source')
                if first=='hybrid': self.configure('hybrid',B,uniform)
                elif first=='early': self.configure('batch',B,depth_limit=1/3)
                else: self.configure('source',B)
                initial=self.model(x)
                prior=estimate_prior(initial/method.get('temperature',1.),B,prior_kind)
            smooth=method.get('prior_smoothing',0.)
            prior=(1-smooth)*prior+smooth*uniform
            self.configure('ccn',B,prior,alpha=alpha,depth_limit=depth,mean_only=method.get('mean_only',False))
            logits=self.model(x)
            output_prior=method.get('output_prior')
            if output_prior:
                q=estimate_prior(logits,B,'em') if output_prior=='refined' else prior
                logits=(logits.reshape(G,B,-1)+q.clamp_min(1e-8).log()[:,None,:]).reshape_as(logits)
            return logits
        raise ValueError(kind)

@torch.inference_mode()
def calibrate(model,dataset,per_class=200):
    x,y=clean_data(dataset,train=True)
    K=model.fc.out_features
    rng=np.random.default_rng(1701)
    ids=np.concatenate([rng.permutation(np.flatnonzero(y==c))[:per_class] for c in range(K)])
    rng.shuffle(ids)
    layers={n:m for n,m in model.named_modules() if isinstance(m,nn.BatchNorm2d)}
    sums={n:torch.zeros(K,m.num_features,device='cuda',dtype=torch.float64) for n,m in layers.items()}
    seconds={n:torch.zeros_like(sums[n]) for n in layers}
    counts=torch.bincount(torch.as_tensor(y[ids],device='cuda'),minlength=K).double()
    context={}
    def hook(name):
        def f(module,args):
            z=args[0].double()
            sums[name].index_add_(0,context['y'],z.mean((2,3)))
            seconds[name].index_add_(0,context['y'],z.square().mean((2,3)))
        return f
    handles=[m.register_forward_pre_hook(hook(n)) for n,m in layers.items()]
    correct=0
    for start in range(0,len(ids),128):
        ix=ids[start:start+128]
        context['y']=torch.as_tensor(y[ix],device='cuda')
        correct+=(model(tensor_images(x[ix],dataset)).argmax(-1)==context['y']).sum().item()
    for h in handles: h.remove()
    stats={n:{'mean':(sums[n]/counts[:,None]).float().cpu(),
              'second':(seconds[n]/counts[:,None]).float().cpu()} for n in layers}
    return {'stats':stats,'train_indices':ids.tolist(),'per_class':per_class,
            'source_calibration_accuracy':correct/len(ids),'dataset':dataset}

def prototype_path(dataset,architecture):
    return HERE/'results'/f'prototypes_{dataset}_{architecture}.pt'

def obtain_predictor(dataset,architecture,per_class=200):
    model=load_backbone(dataset,architecture)
    path=prototype_path(dataset,architecture)
    if not path.exists():
        record=calibrate(model,dataset,per_class)
        record['checkpoint_sha256']=sha256(DOWNLOADS/f'{dataset}_{architecture}.pt')
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(record,path)
        print(f'CALIBRATED {dataset} {architecture}: {len(record["train_indices"])} source images',flush=True)
    p=torch.load(path,map_location='cpu',weights_only=True)
    assert p['checkpoint_sha256']==sha256(DOWNLOADS/f'{dataset}_{architecture}.pt')
    return Predictor(model,p['stats'])

def environment():
    return {'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,
            'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'numpy':np.__version__,
            'cudnn':torch.backends.cudnn.version(),'deterministic_cudnn':True,'tf32':False}
