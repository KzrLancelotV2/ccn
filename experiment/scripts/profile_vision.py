"""Measure useful same-batch throughput in isolated and concurrent processes."""
import argparse,sys,os,json,time,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--out');p.add_argument('--method',default='ccn');p.add_argument('--dataset',default='cifar10');p.add_argument('--go');args=p.parse_args()
if args.worker:
 os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
 import torch,numpy as np
 from src.models import vision_model
 from src.vision_study import make_predictor
 from src.data import cifar
 torch.set_num_threads(2);torch.manual_seed(1701);np.random.seed(1701)
 torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 job=dict(dataset=args.dataset,architecture='resnet50' if args.dataset=='imagenet' else 'resnet20',method=args.method)
 pred=make_predictor(job,'cuda:0')
 if args.dataset=='imagenet':
  from torchvision import datasets,transforms as T
  data=datasets.ImageFolder(str(R/'data/imagenet/train'),T.Compose([T.Resize(232),T.CenterCrop(224),T.ToTensor()]))
 else:data=cifar(args.dataset,True)
 x=torch.stack([data[i][0] for i in range(64)]).cuda()
 with torch.no_grad():
  for _ in range(10):pred(x)
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
  if args.go:
   Path(args.out+'.ready').write_text('ready')
   while not Path(args.go).exists():time.sleep(.1)
  start=time.time();steps=0
  while time.time()-start<20:pred(x);torch.cuda.synchronize();steps+=1
  torch.cuda.synchronize();elapsed=time.time()-start
 Path(args.out).write_text(json.dumps(dict(method=args.method,seconds=elapsed,samples=64*steps,samples_per_second=64*steps/elapsed,peak_memory_bytes=torch.cuda.max_memory_allocated(),note='Fixed clean-source batch, native method only, warmed-up, repeated adaptation for throughput diagnostic')))
else:
 folder=R/'diagnostics'/('profile_'+args.dataset);folder.mkdir(parents=True,exist_ok=True)
 results=[]
 for n in (1,2,4):
  rows=[];processes=[]
  methods=['ccn','tribe'] if n==1 else ['ccn','tribe']*(n//2)
  if n==1:
   for method in methods:
    out=folder/(method+'_isolated.json');log=(folder/(method+'_isolated.log')).open('w')
    subprocess.run([sys.executable,__file__,'--worker','--method',method,'--dataset',args.dataset,'--out',str(out)],stdout=log,stderr=log,check=True)
    rows.append(json.loads(out.read_text()));log.close()
   rate=2/sum(1/r['samples_per_second'] for r in rows)
  else:
   go=folder/f'concurrent{n}.go'
   if go.exists():go.unlink()
   for i,method in enumerate(methods):
    out=folder/f'concurrent{n}_{i}.json';log=(folder/f'concurrent{n}_{i}.log').open('w')
    if Path(str(out)+'.ready').exists():Path(str(out)+'.ready').unlink()
    proc=subprocess.Popen([sys.executable,__file__,'--worker','--method',method,'--dataset',args.dataset,'--out',str(out),'--go',str(go)],stdout=log,stderr=log)
    processes.append((proc,out,log))
   while not all(Path(str(out)+'.ready').exists() for _,out,_ in processes):
    if any(proc.poll() is not None for proc,_,_ in processes):raise RuntimeError('Profile worker failed before barrier')
    time.sleep(.2)
   go.write_text('go')
   for proc,out,log in processes:
    if proc.wait()!=0:raise RuntimeError('Profile worker failed; inspect logs')
    rows.append(json.loads(out.read_text()));log.close()
   rate=sum(r['samples_per_second'] for r in rows)
  results.append(dict(concurrency=n,aggregate_samples_per_second=rate,workers=rows));print(json.dumps(results[-1]),flush=True)
 best=max(results,key=lambda r:r['aggregate_samples_per_second'])
 # Only increase concurrency if measured gain exceeds 10%; leave memory headroom.
 selected=1
 for row in results[1:]:
  if row['aggregate_samples_per_second']>1.1*results[selected.bit_length()-1]['aggregate_samples_per_second'] and sum(w['peak_memory_bytes'] for w in row['workers'])<60*1024**3:selected=row['concurrency']
 (R/'manifests'/('profile_'+args.dataset+'.json')).write_text(json.dumps(dict(results=results,selected_concurrency=selected),indent=2))
