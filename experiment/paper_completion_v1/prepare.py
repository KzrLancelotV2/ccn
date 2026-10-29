"""One source pass creates nested moment-budget artifacts without refitting calibration."""
import argparse,time
import torch
from torch import nn
from .common import *

@torch.inference_mode()
def run(ds):
 setup();fp=identity();out=OUT/'source'/ds
 if (out/'COMPLETE.json').exists():return source_record(ds)
 core=install();original_path=core.prototype_path(ds,'resnet20');original=torch.load(original_path,map_location='cpu',weights_only=True);x,y=core.clean_data(ds,True);ids=np.asarray(original['train_indices'],dtype=np.int64);K=int(y.max()+1)
 assert len(ids)==K*200 and len(np.unique(ids))==len(ids)
 selected=select_subsets(ids,y);selected['reconstruct_200']=ids
 membership={n:np.isin(ids,ix) for n,ix in selected.items()}
 net=core.load_backbone(ds,'resnet20');net.requires_grad_(False);layers={n:m for n,m in net.named_modules() if isinstance(m,nn.BatchNorm2d)}
 sums={v:{n:torch.zeros(K,m.num_features,device='cuda',dtype=torch.float64) for n,m in layers.items()} for v in selected};seconds={v:{n:torch.zeros_like(a) for n,a in d.items()} for v,d in sums.items()};context={}
 def hook(name):
  def f(module,args):
   a=args[0].double();first=a.mean((2,3));second=a.square().mean((2,3))
   for v,mask in context['masks'].items():
    sums[v][name].index_add_(0,context['y'][mask],first[mask]);seconds[v][name].index_add_(0,context['y'][mask],second[mask])
  return f
 handles=[m.register_forward_pre_hook(hook(n)) for n,m in layers.items()];started=time.perf_counter()
 for lo in range(0,len(ids),128):
  hold();ix=ids[lo:lo+128];context['y']=torch.as_tensor(y[ix],device='cuda');context['masks']={v:torch.as_tensor(a[lo:lo+128],device='cuda') for v,a in membership.items()};net(core.tensor_images(x[ix],ds))
 for h in handles:h.remove()
 torch.cuda.synchronize();elapsed=time.perf_counter()-started;files={};worst=0.
 for v,ix in selected.items():
  counts=torch.as_tensor(np.bincount(y[ix],minlength=K),device='cuda',dtype=torch.float64)
  stats={n:dict(mean=(a/counts[:,None]).float().cpu(),second=(seconds[v][n]/counts[:,None]).float().cpu()) for n,a in sums[v].items()}
  if v=='reconstruct_200':
   for n,d in stats.items():
    for k,a in d.items():
     b=original['stats'][n][k];torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6);worst=max(worst,float((a-b).abs().max()))
   continue
  path=out/(v+'.pt');save_pt(path,dict(stats=stats,train_indices=ix.tolist(),dataset=ds,variant=v,source_pool_sha256=ahash(ids),original_prototypes_sha256=sha(original_path),fingerprint=fp));files[path.name]=sha(path)
 m=dict(complete=True,dataset=ds,fingerprint=fp,files=files,original_prototypes_sha256=sha(original_path),original_source_pool_sha256=ahash(ids),source_images_processed=len(ids),source_only=True,nested_subsets=True,original200_reconstruction_passed=True,reconstruction_max_abs=worst,shared_source_pass_seconds=elapsed,timing_qualification='Preparation wall time for9 nested subsets jointly, not isolated per-method source preparation.',physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],completed_utc=now())
 atomic(out/'COMPLETE.json',m);print(json.dumps(m),flush=True);return m

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);run(p.parse_args().dataset)
