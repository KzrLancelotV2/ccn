"""Isolated complete native pipelines; held Tiny CUDA contexts are left untouched."""
import argparse,json,os,subprocess,time,gc,sys
import numpy as np
import torch
from .common import *
from .runner import data,OLD_CFG
from core import setup,obtain_predictor,estimate_prior
from balanced_warmup import BalancedWarmup
from src.models import NORMALIZATION
from src.vision_study import make_predictor

def idle(gpu):
    info=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    active=[]
    for line in info.splitlines():
        if not line.strip().isdigit():continue
        pid=int(line.strip())
        if pid==os.getpid():continue
        try:state=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]
        except FileNotFoundError:continue
        if state not in ('T','t','Z'):active.append(pid)
    if active:raise RuntimeError(f'GPU{gpu} has active unrelated compute processes {active}; timing must wait')
    return info

def pipeline(ds,method):
    if method!='ccn':return make_predictor(dict(dataset=ds,architecture='resnet20',method=method,seed=101),'cuda')
    p=obtain_predictor(ds,'resnet20');p.model.requires_grad_(False);w=BalancedWarmup(ds,'resnet20');w.reset()
    mean,std=NORMALIZATION[ds];mean=torch.tensor(mean,device='cuda')[None,:,None,None];std=torch.tensor(std,device='cuda')[None,:,None,None]
    tw=OLD_CFG['warmup_temperatures'][ds+'_resnet20']
    def forward(x):
        images=(x-mean)/std;warm=w.predict(images);q=estimate_prior(warm/tw,len(images),'em')
        p.configure('ccn',len(images),q,alpha=.5);z=p.model(images);w.update(images,warm)
        return z
    return forward

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--method',required=True);args=ap.parse_args()
    setup();torch.use_deterministic_algorithms(True);identity=frozen();gpu=int(os.environ['CUDA_VISIBLE_DEVICES']);t=CFG['timing']
    path=OUT/'timing'/f'{args.dataset}__{args.method}.json'
    if path.exists():assert json.loads(path.read_text())['fingerprint']==identity;return
    j=dict(dataset=args.dataset,architecture='resnet20',corruption='gaussian_noise',severity=5,regime='shuffled',seed=101,batch_size=64)
    x,y,ids=data(j);ids=ids[:len(ids)//64*64]
    images=torch.as_tensor(np.ascontiguousarray(x[ids].transpose(0,3,1,2)),device='cuda').float().div_(255)
    rows=[]
    for rep in range(t['repetitions']):
        snapshot=idle(gpu);p=pipeline(args.dataset,args.method);steps=0
        with torch.no_grad():
            for b in range(t['warmup_batches']):p(images[b*64:(b+1)*64]).argmax(-1)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        with torch.no_grad():
            while time.perf_counter()-start<t['seconds_per_repetition']:
                b=(steps+t['warmup_batches'])%(len(images)//64);p(images[b*64:(b+1)*64]).argmax(-1)
                torch.cuda.synchronize();steps+=1
        elapsed=time.perf_counter()-start;idle(gpu)
        rows.append(dict(repetition=rep,batches=steps,samples=steps*64,seconds=elapsed,milliseconds_per_image=1000*elapsed/(steps*64),samples_per_second=steps*64/elapsed,peak_memory_bytes=torch.cuda.max_memory_allocated(),device_process_snapshot=snapshot))
        del p;gc.collect();torch.cuda.empty_cache()
    atomic(path,dict(dataset=args.dataset,method=args.method,fingerprint=identity,complete=True,physical_gpu=gpu,device=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),
                    workload=j,measurements=rows,median_milliseconds_per_image=float(np.median([r['milliseconds_per_image'] for r in rows])),median_samples_per_second=float(np.median([r['samples_per_second'] for r in rows])),peak_memory_bytes=max(r['peak_memory_bytes'] for r in rows),
                    included='Input normalization, native inference, method updates, argmax, CUDA synchronization; CCN has three forwards',excluded='Loading/preprocessing to RGB tensor, source preparation, reset/model loading, output EM',
                    note='Isolated A100 computation; suspended Tiny contexts retain memory but execute no kernels. Allocated peak includes the common preloaded RGB stream. Representative Gaussian-noise severity-five timing, not all-corruption average.',completed_utc=now()))
    print('TIMING_COMPLETE',args.dataset,args.method,flush=True)

if __name__=='__main__':main()
