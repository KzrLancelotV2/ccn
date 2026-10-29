import argparse
import gc
import os
import subprocess
import time
import torch
from .common import *
from .adapters import source_model,build


def pids():
    text=subprocess.check_output(['nvidia-smi',f'--id={os.environ["CUDA_VISIBLE_DEVICES"]}','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    return {int(x) for x in text.splitlines() if x.strip().isdigit()}


def run(method,name):
    setup();fp=identity();p=OUT/'timing'/f'{method}__{name}.json'
    if p.exists():
        m=json.loads(p.read_text());assert m['complete'] and m['fingerprint']==fp;return
    assert (OUT/'ACCURACY_COMPLETE.json').exists() and not pids()
    images,_,ids=ordered(name,'gaussian_noise',5,'shuffled',101);ids=ids[:len(ids)//64*64];x=rgb(images,ids)
    torch.cuda.synchronize();owner=pids();assert len(owner)==1
    rows=[]
    for rep in range(3):
        assert pids()==owner
        net=source_model(name);seed(101);a=build(method,name,net);del net;gc.collect();torch.cuda.empty_cache()
        for b in range(10):a(x[b*64:(b+1)*64])[0].argmax(1)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();steps=0
        while time.perf_counter()-start<20:
            b=(steps+10)%(len(x)//64);a(x[b*64:(b+1)*64])[0].argmax(1);torch.cuda.synchronize();steps+=1
        elapsed=time.perf_counter()-start;assert pids()==owner
        assert all(torch.isfinite(p).all() for p in a.model.parameters())
        rows.append(dict(repetition=rep,samples=steps*64,seconds=elapsed,ms_per_image=1000*elapsed/(steps*64),peak_memory_bytes=torch.cuda.max_memory_allocated()))
        del a;gc.collect();torch.cuda.empty_cache()
    atomic(p,dict(complete=True,fingerprint=fp,method=method,profile=name,device=torch.cuda.get_device_name(),torch_version=str(torch.__version__),measurements=rows,
                  median_ms_per_image=float(np.median([r['ms_per_image'] for r in rows])),peak_memory_bytes=max(r['peak_memory_bytes'] for r in rows),
                  included='Native adapter forward/update, argmax and synchronization. Common GPU input stream memory.',excluded='Model construction, data loading, source preparation, diagnostic wrappers, output EM.',
                  qualification='Do not compare directly with existing A100 timings if this device is L40.',completed_utc=now()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--profile',required=True);a=p.parse_args();run(a.method,a.profile)
