"""Finite queue on idle GPUs 0/1/3. Preserve raw results and never duplicate workers."""
import fcntl,subprocess,sys,time,traceback
from .common import *
LOG=ROOT/'logs/note_cifar10_v1'

def stage(name,**kw):
 r=dict(stage=name,updated_utc=now(),**kw);atomic(OUT/'progress.json',r);print(json.dumps(r),flush=True)

def available():
 s=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
 a={int(l.split(',')[0]):[int(x.strip()) for x in l.split(',')[1:]] for l in s.splitlines()}
 return [g for g in CFG['candidate_gpus'] if a[g][0]==0 and a[g][1]<256]

def launch(module,args,gpu,logname):
 hold();log=(LOG/logname).open('a')
 p=subprocess.Popen([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
 return p,log

def wait(handles,name,total=None):
 try:
  while any(p.poll() is None for p,_ in handles):
   hold();assert all(p.poll() in (None,0) for p,_ in handles),'NOTE subprocess failed; inspect logs'
   n=sum((OUT/'conditions'/key(j)/'summary.json').exists() for j in jobs())
   stage(name,completed=n,total=684);time.sleep(15)
  assert all(p.returncode==0 for p,_ in handles),'NOTE subprocess failed; inspect logs'
 finally:
  for p,log in handles:
   if p.poll() is None:p.terminate();p.wait(timeout=30)
   log.close()

def freeze():
 if (OUT/'FROZEN.json').exists():return identity()
 paths=list(PKG.glob('*.py'))+[PKG/'protocol.json']+list((OUT).glob('preflight_gpu_*.json'))
 paths+=[ROOT/'src/models.py',ROOT/'src/data.py',ROOT/'src/vision_study.py',ROOT/'third_party/pytorch-cifar-models/pytorch_cifar_models/resnet.py',REFERENCE/'cifar_native_per_condition.csv',REFERENCE/'COMPLETE.json']
 paths+=[UPSTREAM/p for p in ['learner/note.py','learner/dnn.py','utils/iabn.py','utils/memory.py','utils/loss_functions.py','conf.py','main.py','tta.sh']]
 paths+=[ROOT/'manifests'/f'asset_{s}.json' for s in ['cifar10','cifar10c','cifar10_resnet20']]
 paths+=[ROOT/'checkpoints/cifar10_resnet20-4118986f.pt']
 atomic(OUT/'FROZEN.json',dict(protocol=CFG,files={str(p.relative_to(ROOT)):sha(p) for p in paths},frozen_utc=now(),before_target_evaluation=True))
 return identity()

def dispatch(js,gpus,fp,phase):
 pending=[]
 for j in js:
  if (OUT/'conditions'/key(j)/'summary.json').exists():verify(j,fp)
  else:pending.append(j)
 handles=[]
 for i,gpu in enumerate(gpus):
  subset=pending[i::len(gpus)]
  if not subset:continue
  path=OUT/f'jobs_gpu_{gpu}.json';atomic(path,subset)
  p,log=launch('note_cifar10_v1.runner',['--jobs',str(path)],gpu,f'worker_gpu_{gpu}.log');handles.append((p,log))
  atomic(OUT/f'worker_process_{gpu}.json',dict(pid=p.pid,physical_gpu=gpu,jobs=len(subset),phase=phase,started_utc=now()))
 wait(handles,phase)
 p,log=launch('note_cifar10_v1.report',[],-1,'report.log');wait([(p,log)],phase+'_audit')

def main():
 OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
 lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for p in Path('/proc').glob('[0-9]*'):
  try:a=(p/'cmdline').read_bytes().split(b'\0')
  except OSError:continue
  if b'note_cifar10_v1.runner' in a or b'note_cifar10_v1.validate' in a:raise RuntimeError('Surviving NOTE process '+p.name)
 atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now()))
 try:
  hold();locked=OUT/'PROTOCOL_LOCK.json'
  if locked.exists():assert json.loads(locked.read_text())['protocol']==CFG
  else:atomic(locked,dict(protocol=CFG,locked_utc=now(),before_target_evaluation=True))
  while not available():stage('waiting_for_idle_gpu');time.sleep(30);hold()
  gpus=available()
  if not (OUT/'FROZEN.json').exists():
   hs=[]
   for gpu in gpus:
    if (OUT/f'preflight_gpu_{gpu}.json').exists():assert json.loads((OUT/f'preflight_gpu_{gpu}.json').read_text())['passed'];continue
    hs.append(launch('note_cifar10_v1.validate',[],gpu,f'preflight_gpu_{gpu}.log'))
   wait(hs,'source_only_validation')
  gpus=[g for g in gpus if (OUT/f'preflight_gpu_{g}.json').exists() and json.loads((OUT/f'preflight_gpu_{g}.json').read_text())['passed']]
  assert gpus;fp=freeze();atomic(OUT/'matrix.json',jobs())
  if (OUT/'COMPLETE.json').exists():assert json.loads((OUT/'COMPLETE.json').read_text())['aggregate_sha256']==sha(OUT/'aggregate.json');return
  for phase,subset in [('clean',jobs()[:9]),('severity5_pilot',jobs()[9:99]),('remaining_matrix',jobs()[99:])]:
   time.sleep(5);assert all(g in available() for g in gpus),'Previously idle GPU now occupied; preserve completions'
   dispatch(subset,gpus,fp,phase)
   atomic(OUT/(phase.upper()+'_COMPLETE.json'),dict(complete=True,conditions=len(subset),completed_utc=now(),aggregate_sha256=sha(OUT/'aggregate.json')))
  p,log=launch('note_cifar10_v1.report',['--require-complete'],-1,'report.log');wait([(p,log)],'final_raw_audit')
  atomic(OUT/'COMPLETE.json',dict(complete=True,conditions=684,corrupted_conditions=675,fingerprint=fp,aggregate_sha256=sha(OUT/'aggregate.json'),per_condition_sha256=sha(OUT/'per_condition.csv'),completed_utc=now()))
  stage('complete',completed=684,total=684)
 except Exception as e:
  atomic(OUT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));stage('failed',error=repr(e));raise
if __name__=='__main__':main()
