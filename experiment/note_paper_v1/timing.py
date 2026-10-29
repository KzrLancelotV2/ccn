"""Isolated native NOTE timing using the existing paper's 3x20-second protocol."""
import argparse,gc,subprocess,time
import torch
from .common import *
from .data import ordered,rgb
from .models import trained,adapter

def processes(gpu):
 s=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
 return {int(v) for v in s.splitlines() if v.strip().isdigit()},s

def isolation(gpu,owner):
 pids,s=processes(gpu);assert pids==owner,f'GPU{gpu} process set changed: expected {owner}, got {pids}';return s

def run(name):
 setup();fp=eval_identity();gpu=int(os.environ['CUDA_VISIBLE_DEVICES']);assert gpu==0
 p=OUT/'timing'/f'{name}.json'
 if p.exists():
  m=json.loads(p.read_text());assert m['fingerprint']==fp and m['complete'];return
 assert (OUT/'SOURCE_COMPLETE.json').exists() and (OUT/'ACCURACY_COMPLETE.json').exists()
 # nvidia-smi reports host PIDs; this SSH environment has a different PID namespace.
 # Acquire our sole host PID by creating a context on an audited-empty, locked GPU.
 isolation(gpu,set())
 images,_,ids=ordered(name,'gaussian_noise',5,'shuffled',101);ids=ids[:len(ids)//64*64];x=rgb(images,ids);torch.cuda.synchronize();owner,_=processes(gpu);assert len(owner)==1
 rows=[];t=CFG['timing']
 for rep in range(t['repetitions']):
  snapshot=isolation(gpu,owner);seed(101);net=trained(name);pmodel=adapter(name,net,10**12);del net;gc.collect();torch.cuda.empty_cache()
  with torch.no_grad():
   for b in range(t['warmup_batches']):pmodel(x[b*64:(b+1)*64]).argmax(1)
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();steps=0
  with torch.no_grad():
   while time.perf_counter()-start<t['seconds_per_repetition']:
    b=(steps+t['warmup_batches'])%(len(x)//64);pmodel(x[b*64:(b+1)*64]).argmax(1);torch.cuda.synchronize();steps+=1
  elapsed=time.perf_counter()-start;isolation(gpu,owner)
  rows.append(dict(repetition=rep,batches=steps,samples=steps*64,seconds=elapsed,milliseconds_per_image=1000*elapsed/(steps*64),samples_per_second=steps*64/elapsed,peak_memory_bytes=torch.cuda.max_memory_allocated(),device_process_snapshot=snapshot))
  del pmodel;gc.collect();torch.cuda.empty_cache()
 atomic(p,dict(complete=True,fingerprint=fp,profile=name,model_sha256=source_complete(name)['model_sha256'],physical_gpu=gpu,device=torch.cuda.get_device_name(),torch_version=str(torch.__version__),measurements=rows,median_milliseconds_per_image=float(np.median([r['milliseconds_per_image'] for r in rows])),median_samples_per_second=float(np.median([r['samples_per_second'] for r in rows])),peak_memory_bytes=max(r['peak_memory_bytes'] for r in rows),included='Native inference, input normalization, PBRS insertion, BN/gradient updates, argmax, synchronization. Common RGB stream included in memory.',excluded='Source fitting, source-reference forward, model construction, output EM, data loading.',completed_utc=now()))
 print('TIMING_COMPLETE',name,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--profile',required=True);run(p.parse_args().profile)
