import argparse,os,sys,time,json,random
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader,Subset
from torchvision import datasets,transforms as T
from src.models import ROOT,vision_model
from src.data import cifar,require_asset
from src.ttn import obtain_prior,replace_bn,regularizer,train_augmentation,TTNBatchNorm

class Augmented(Dataset):
 def __init__(self,base,dataset):self.base=base;self.aug=train_augmentation(dataset)
 def __len__(self):return len(self.base)
 def __getitem__(self,i):
  x,y=self.base[i];return self.aug(x),y

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--architecture',required=True)
 p.add_argument('--device',default='cuda:0');p.add_argument('--smoke',action='store_true');args=p.parse_args()
 torch.set_num_threads(2);torch.manual_seed(1701);np.random.seed(1701);random.seed(1701)
 torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 name=args.dataset+'_'+args.architecture;folder=ROOT/'checkpoints/calibration'
 dst=folder/(name+('_ttn_SMOKE.pt' if args.smoke else '_ttn.pt'))
 if dst.exists():print('TTN_ALREADY_COMPLETE',dst);return
 start=time.time()
 if args.dataset=='imagenet':
  require_asset('imagenet');source=datasets.ImageFolder(str(ROOT/'data/imagenet/train'),transform=T.Compose([T.Resize(232),T.CenterCrop(224),T.ToTensor()]))
 else:source=cifar(args.dataset,True)
 rng=np.random.default_rng(1701);prior_ids=rng.permutation(len(source))[:16 if args.smoke else 1024]
 model=vision_model(args.dataset,args.architecture,args.device)
 prior=obtain_prior(model,DataLoader(Subset(source,prior_ids.tolist()),batch_size=32,num_workers=2),args.device)
 replace_bn(model,prior)
 frozen={n:t.detach().cpu().clone() for n,t in model.state_dict().items() if not n.endswith('.alpha')}
 params=[m.alpha for m in model.modules() if isinstance(m,TTNBatchNorm)]
 lr=.00025 if args.dataset=='imagenet' else .001;bs=64 if args.dataset=='imagenet' else 200
 opt=torch.optim.Adam(params,lr=lr);epochs=1 if args.smoke else 30
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
 progress=[];epoch_ids=[]
 for epoch in range(epochs):
  ids=rng.permutation(len(source))[:200 if args.smoke else 64000 if args.dataset=='imagenet' else len(source)]
  epoch_ids.append(ids.tolist());loader=DataLoader(Augmented(Subset(source,ids.tolist()),args.dataset),batch_size=bs,shuffle=False,num_workers=4,pin_memory=True)
  losses=[];mse_values=[]
  for x,y in loader:
   opt.zero_grad(set_to_none=True)
   ce=torch.nn.functional.cross_entropy(model(x.to(args.device)),y.to(args.device));mse=regularizer(model)
   loss=ce+mse
   if not torch.isfinite(loss):raise ValueError('Nonfinite TTN training loss')
   loss.backward();opt.step()
   with torch.no_grad():
    for a in params:a.clamp_(0,1)
   losses.append(float(ce.detach()));mse_values.append(float(mse.detach()))
  scheduler.step();row=dict(epoch=epoch+1,ce=float(np.mean(losses)),mse=float(np.mean(mse_values)),elapsed=time.time()-start)
  progress.append(row);print(json.dumps(row),flush=True)
  (ROOT/'manifests'/('ttn_progress_'+name+('_SMOKE' if args.smoke else '')+'.json')).write_text(json.dumps(row))
 for n,t in model.state_dict().items():
  if not n.endswith('.alpha') and not torch.equal(t.cpu(),frozen[n]):raise ValueError('Frozen model value changed: '+n)
 payload=dict(complete=True,smoke=args.smoke,prior={n:t.cpu() for n,t in prior.items()},
  alpha={n:m.alpha.detach().cpu() for n,m in model.named_modules() if isinstance(m,TTNBatchNorm)},
  dataset=args.dataset,architecture=args.architecture,prior_indices=prior_ids.tolist(),epoch_indices=epoch_ids,
  epochs=epochs,lr=lr,seed=1701,batch_size=bs,progress=progress,source_partition='train',seconds=time.time()-start,
  implementation='independent paper reproduction; explicit augmentation strengths and projected alpha; see configs/vision_v1.json')
 tmp=dst.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(dst)
 print('TTN_COMPLETE',dst,flush=True)
if __name__=='__main__':main()
