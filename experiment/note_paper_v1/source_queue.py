"""Finite source queue. Exclusive GPU file locks are shared with the eval queue."""
import fcntl,subprocess,sys,time,traceback
from .common import *

def idle():
 s=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
 return [v[0] for l in s.splitlines() if (v:=[int(x.strip()) for x in l.split(',')])[0] in [0,1,3] and v[1]==0 and v[2]<256]

def freeze():
 if (OUT/'SOURCE_FROZEN.json').exists():return source_identity()
 files=[PKG/n for n in ['__init__.py','protocol.json','common.py','models.py','data.py','train.py','source_gate.py','source_queue.py']]
 files+=list((ROOT/'note_cifar10_v1').glob('*.py'))+[ROOT/'note_cifar10_v1/protocol.json']
 files+=[ROOT/p for p in ['src/models.py','src/data.py','src/vision_study.py','third_party/pytorch-cifar-models/pytorch_cifar_models/resnet.py','third_party/pytorch-cifar-models/pytorch_cifar_models/vgg.py','third_party/NOTE/learner/dnn.py','third_party/NOTE/learner/note.py','third_party/NOTE/utils/iabn.py','third_party/NOTE/utils/memory.py','third_party/NOTE/utils/loss_functions.py','third_party/NOTE/conf.py','third_party/NOTE/tta.sh','results/tiny_v1/inventory.json','results/tiny_v1/cache_manifest.json','results/paper_followup_v1/clean/cohort.json']]
 atomic(OUT/'SOURCE_FROZEN.json',dict(protocol=CFG,files={str(p.relative_to(ROOT)):sha(p) for p in files},created_utc=now(),before_matched_source_training=True))
 return source_identity()

def main():
 OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
 queue=(OUT/'source_queue.lock').open('a');fcntl.flock(queue,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for p in Path('/proc').glob('[0-9]*'):
  try:args=(p/'cmdline').read_bytes().split(b'\0')
  except OSError:continue
  if b'note_paper_v1.train' in args:raise RuntimeError('Surviving NOTE source worker '+p.name)
 f=freeze();pending=[n for n in CFG['execution']['source_priority'] if not (source_dir(n)/'COMPLETE.json').exists()];active={};dispatched=[]
 atomic(OUT/'source_queue_owner.json',dict(pid=os.getpid(),started_utc=now()))
 try:
  while pending or active:
   hold()
   for gpu,(p,log,lock,name) in list(active.items()):
    if p.poll() is not None:
     assert p.returncode==0,'Source worker failed: '+name;source_complete(name);log.close();lock.close();del active[gpu]
   for gpu in idle():
    if not pending or gpu in active:continue
    lock=(OUT/f'gpu_{gpu}.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:lock.close();continue
    name=pending.pop(0);log=(LOG/f'source_{name}.log').open('a')
    p=subprocess.Popen([sys.executable,'-u','-m','note_paper_v1.train','--profile',name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
    active[gpu]=(p,log,lock,name);dispatched.append(name);atomic(source_dir(name)/'process.json',dict(pid=p.pid,gpu=gpu,started_utc=now()))
   if not pending:atomic(OUT/'TRAIN_DISPATCH_COMPLETE.json',dict(all_source_jobs_dispatched=True,updated_utc=now()))
   atomic(OUT/'source_progress.json',dict(active={str(g):v[3] for g,v in active.items()},pending=pending,complete=[n for n in CFG['profiles'] if (source_dir(n)/'COMPLETE.json').exists()],updated_utc=now()));time.sleep(15)
  atomic(OUT/'SOURCE_COMPLETE.json',dict(complete=True,profiles=list(CFG['profiles']),source_fingerprint=f,completed_utc=now()))
 except Exception as e:atomic(OUT/'SOURCE_FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));raise
 finally:
  for p,log,lock,name in active.values():
   if p.poll() is None:p.terminate();p.wait(timeout=30)
   log.close();lock.close()
if __name__=='__main__':main()
