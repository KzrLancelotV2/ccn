"""Synthetic-input compute estimate only; never an accuracy experiment.
Runs alongside the current job, so rates are conservative/non-isolated.
Artificial class moments reproduce tensor dimensions, not source calibration.
"""
import os,sys,time,json,gc
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import torch,numpy as np
from src.models import vision_model
from src.baselines import build_cifar
from src.normalization import MomentPredictor,output_em
from src.ttn import replace_bn
torch.set_num_threads(2);torch.manual_seed(1701);np.random.seed(1701)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
torch.use_deterministic_algorithms(True)
x=torch.rand(64,3,224,224,device='cuda:0');rows=[]
for method in ['source','batch_bn','ttn','ccn','balanced_bn','unmix_tns','tent','tribe']:
 model=vision_model('imagenet','resnet50','cuda:0')
 if method=='ccn':
  moments={n:dict(mean=m.running_mean.cpu()[None].repeat(1000,1),second=(m.running_var+m.running_mean.square()).cpu()[None].repeat(1000,1)) for n,m in model.named_modules() if isinstance(m,torch.nn.BatchNorm2d)}
  normalizer=MomentPredictor(model,moments,1000);pred=lambda v:normalizer(v,'ccn',False)
 elif method=='ttn':
  prior={n:torch.full_like(m.running_mean,.5) for n,m in model.named_modules() if isinstance(m,torch.nn.BatchNorm2d)}
  pred=replace_bn(model,prior).requires_grad_(False)
 else:pred=build_cifar(method,model,'imagenet')
 with torch.no_grad():
  for _ in range(2):output_em(pred(x).detach())
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.time()
  for _ in range(8):output_em(pred(x).detach())
  torch.cuda.synchronize();seconds=time.time()-start
 row=dict(method=method,samples=512,seconds=seconds,samples_per_second=512/seconds,peak_bytes=torch.cuda.max_memory_allocated())
 rows.append(row);print(json.dumps(row),flush=True)
 del pred,model
 if method=='ccn':del normalizer,moments
 gc.collect();torch.cuda.empty_cache()
out=R/'manifests/imagenet_eta_probe.json';out.write_text(json.dumps(dict(rows=rows,scientific_results=False,note='Synthetic RGB inputs; artificial class moments only for computational dimensions; TTN alpha=.5; full-sized ImageNet ResNet50, B64, FP32 TF32 disabled. Output EM included. Concurrent CIFAR TTN training may reduce throughput. EATA bounded by forward/TENT costs, not directly measured. Excludes disk JPEG decode and source post-training.'),indent=2))
