"""Source-only ImageNet moments and EATA Fisher, never validation images."""
import sys,time,json,os
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader,Subset
from torchvision import datasets,transforms as T
from src.models import ROOT,vision_model
from src.data import require_asset,calibration_subset
from src.normalization import collect_moments
from src.baselines import calibrate_fisher
torch.set_num_threads(2);torch.manual_seed(1701)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
require_asset('imagenet');start=time.time()
data=datasets.ImageFolder(str(ROOT/'data/imagenet/train'),T.Compose([T.Resize(232),T.CenterCrop(224),T.ToTensor()]))
subset,ids=calibration_subset(data,200,1701);out=ROOT/'checkpoints/calibration';name='imagenet_resnet50'
moments=collect_moments(vision_model('imagenet','resnet50','cuda:0'),DataLoader(subset,batch_size=32,num_workers=8,pin_memory=True),1000,'cuda:0')
tmp=out/(name+'_moments.tmp');torch.save(dict(moments=moments,indices=ids.tolist(),partition='train',per_class=200,seed=1701),tmp);tmp.replace(out/(name+'_moments.pt'))
fishers=calibrate_fisher(vision_model('imagenet','resnet50','cuda:0'),DataLoader(Subset(data,ids[:2000].tolist()),batch_size=64,num_workers=8,pin_memory=True))
tmp=out/(name+'_fisher.tmp');torch.save(dict(fishers={n:[t.cpu() for t in pair] for n,pair in fishers.items()},indices=ids[:2000].tolist(),partition='train'),tmp);tmp.replace(out/(name+'_fisher.pt'))
(ROOT/'manifests/calibration_imagenet_resnet50.json').write_text(json.dumps(dict(status='ready',partition='train',moment_samples=len(ids),fisher_samples=2000,seconds=time.time()-start),indent=2))
print('IMAGENET_CALIBRATION_COMPLETE',flush=True)
