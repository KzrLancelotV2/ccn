"""Durable worker: fresh method state per stream; atomic per-condition results."""
import argparse,os,sys,json,time,random,hashlib
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from src.models import ROOT
from src.vision_study import protocol,key,fingerprint,evaluation_data,stream_indices,make_predictor,reused_results
from src.normalization import output_em

def evaluate(job,device,limit=0,diagnostic=''):
 torch.manual_seed(job['seed']);np.random.seed(job['seed']);random.seed(job['seed'])
 folder=ROOT/('diagnostics/vision_v1/'+diagnostic if diagnostic else 'results/vision_v1')/key(job)
 folder.mkdir(parents=True,exist_ok=True)
 summary=folder/'summary.json';identity=fingerprint()
 reused=reused_results().get(key(job)) if not diagnostic else None
 if reused and reused['complete_condition']:return reused
 if summary.exists():
  old=json.loads(summary.read_text())
  if old['fingerprint']!=identity or old['job']!=job:raise ValueError('Existing result provenance mismatch')
  return old
 data,labels,base=evaluation_data(job['dataset'],job['corruption'],job['severity'])
 ids=stream_indices(labels,base,job['regime'],job['seed'])
 if limit:ids=ids[:limit]
 p=make_predictor(job,device)
 loader=DataLoader(Subset(data,ids.tolist()),batch_size=64,shuffle=False,num_workers=0 if job['dataset'].startswith('cifar') else 4,pin_memory=True)
 predictions={};classes=int(labels.max()+1)
 if device.startswith('cuda'):torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
 started=time.time();first_time=None
 for bi,(x,_) in enumerate(loader):
  x=x.to(device,non_blocking=True)
  with torch.no_grad():
   result=p(x)
   if not isinstance(result,dict):
    result=result.detach();result={'native':result,'output_em':output_em(result)}
   for name,logits in result.items():
    if not torch.isfinite(logits).all():raise ValueError('Nonfinite predictions')
    predictions.setdefault(name,[]).append(logits.argmax(-1).detach().cpu().numpy())
  if first_time is None:first_time=time.time()-started
  if bi%50==0:print(json.dumps(dict(event='batch',key=key(job),batch=bi,samples=min((bi+1)*64,len(ids)))),flush=True)
 if device.startswith('cuda'):torch.cuda.synchronize()
 seconds=time.time()-started;truth=labels[ids]
 predictions={n:np.concatenate(v) for n,v in predictions.items()}
 counts=np.bincount(truth,minlength=classes)
 metrics={}
 for name,pred in predictions.items():
  correct=np.bincount(truth,weights=(pred==truth),minlength=classes)
  metrics[name]=dict(accuracy=float((pred==truth).mean()),balanced_accuracy=float((correct[counts>0]/counts[counts>0]).mean()))
 temp=folder/'predictions.tmp.npz';np.savez_compressed(temp,indices=ids,labels=truth,**predictions);temp.replace(folder/'predictions.npz')
 row=dict(job=job,fingerprint=identity,samples=len(ids),stream_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
  class_counts=counts.tolist(),complete_condition=not bool(limit or diagnostic),metrics=metrics,
  pipeline_seconds=seconds,first_batch_seconds=first_time,peak_memory_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
  timing_note='Includes input pipeline and added EM readouts; shared-GPU timings are not isolated efficiency measurements',
  predictions_sha256=hashlib.sha256((folder/'predictions.npz').read_bytes()).hexdigest())
 if reused:
  if reused['stream_sha256']!=row['stream_sha256']:raise ValueError('Legacy stream mismatch')
  row['new_native_metrics']=row['metrics']['native']
  row['native_readout_reused']=reused['provenance']
  row['metrics']['native']=reused['metrics']['native']
  row['native_accuracy_difference_for_port_audit']=row['new_native_metrics']['accuracy']-row['metrics']['native']['accuracy']
  if abs(row['native_accuracy_difference_for_port_audit'])>.001:raise ValueError('BatchBN legacy-port discrepancy exceeds 0.1 percentage point')
 tmp=summary.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2));tmp.replace(summary)
 del p
 if device.startswith('cuda'):torch.cuda.empty_cache()
 return row

def main():
 p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);p.add_argument('--device',default='cuda:0')
 p.add_argument('--limit',type=int,default=0);p.add_argument('--diagnostic',default='');args=p.parse_args()
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 jobs=json.loads(Path(args.jobs).read_text())
 if args.limit and not args.diagnostic:raise ValueError('Truncation must use diagnostic namespace')
 for job in jobs:
  row=evaluate(job,args.device,args.limit,args.diagnostic)
  print(json.dumps(dict(event='complete',key=key(job),samples=row['samples'],seconds=row.get('pipeline_seconds'),reused=row.get('reused',False))),flush=True)
if __name__=='__main__':main()
