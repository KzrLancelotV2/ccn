"""Finite evaluation queue; shares physical-GPU locks with the source-training queue."""
import fcntl,subprocess,sys,time,traceback
from .common import *
from .source_queue import idle
from .evidence import directory,verify,segments,control_job,REFERENCE,other_stream_path

def freeze():
 p=OUT/'EVAL_FROZEN.json'
 if p.exists():return eval_identity()
 smoke=OUT/'CPU_EVAL_SMOKE.json';assert json.loads(smoke.read_text())['passed']
 files=list(PKG.glob('*.py'))+[PKG/'protocol.json',REFERENCE,smoke]
 files+=[stream_path for j in jobs() if (stream_path:=other_stream_path(j)) is not None]
 files+=[ROOT/r for r in ['src/normalization.py','cifar_focused_v1/common.py','results/tiny_v1/CORRUPTION_aggregate.json','results/tiny_v1/CORRUPTION_COMPLETE.json','results/paper_followup_v1/aggregate.json','results/paper_followup_v1/COMPLETE.json','results/vgg_backbone_v1/aggregate.json','results/vgg_backbone_v1/COMPLETE.json','results/eata_fisher_fix_v1/aggregate.json','results/eata_fisher_fix_v1/COMPLETE.json','results/cifar_focused_v1/aggregate.json','results/transition_robustness_v1/aggregate.json']]
 atomic(p,dict(source_fingerprint=source_identity(),files={str(p.relative_to(ROOT)):sha(p) for p in files},protocol=CFG,before_matched_target_evaluation=True,created_utc=now()))
 return eval_identity()

def progress(stage,done,active,**kw):
 r=dict(stage=stage,completed=len(done),expected=2188,by_profile={n:sum(j['profile']==n and key(j) in done for j in jobs()) for n in CFG['profiles']},active={str(g):dict(pid=v[0].pid,profile=v[3][0]['profile'],phase=v[3][0]['phase'],jobs=len(v[3])) for g,v in active.items()},updated_utc=now(),**kw)
 atomic(OUT/'progress.json',r)

def launch(module,args,gpu,label):
 log=(LOG/(label+'.log')).open('a');p=subprocess.Popen([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
 return p,log

def ready(j,gpu,done):
 if not (source_dir(j['profile'])/'COMPLETE.json').exists():return False
 if j['phase']=='transition':
  if not all(key(control_job(j,c)) in done for c in segments(j)):return False
  # Replay on the same physical A100 as the first-clean reference.
  first=json.loads((directory(control_job(j,'clean'))/'summary.json').read_text())
  if int(first['physical_gpu'])!=gpu:return False
 return True

def main():
 OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
 lock=(OUT/'eval_queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for p in Path('/proc').glob('[0-9]*'):
  try:a=(p/'cmdline').read_bytes().split(b'\0')
  except OSError:continue
  if any(m in a for m in [b'note_paper_v1.runner',b'note_paper_v1.validation',b'note_paper_v1.timing']):raise RuntimeError('Surviving NOTE evaluation process '+p.name)
 atomic(OUT/'eval_queue_owner.json',dict(pid=os.getpid(),started_utc=now()));active={};done=set();counter=0;aux=None
 try:
  fp=freeze();js=jobs();atomic(OUT/'matrix.json',js)
  if (OUT/'COMPLETE.json').exists():
   m=json.loads((OUT/'COMPLETE.json').read_text());assert m['fingerprint']==fp and m['aggregate_sha256']==sha(OUT/'aggregate.json');return
  for j in js:
   if (directory(j)/'summary.json').exists():verify(j,fp);done.add(key(j))
  while len(done)<len(js) or active:
   hold();assert not (OUT/'SOURCE_FAILURE.json').exists(),'Source queue failed; inspect SOURCE_FAILURE.json'
   for gpu,(p,log,gl,subset) in list(active.items()):
    if p.poll() is not None:
     assert p.returncode==0,f'Evaluation failed on GPU{gpu}; inspect worker log'
     for j in subset:verify(j,fp,check_stream=False);done.add(key(j))
     log.close();gl.close();del active[gpu]
   # Give all four source fits first access to an idle GPU.
   if (OUT/'TRAIN_DISPATCH_COMPLETE.json').exists():
    busy={key(j) for v in active.values() for j in v[3]}
    for gpu in idle():
     if gpu in active:continue
     available=[j for j in js if key(j) not in done and key(j) not in busy and ready(j,gpu,done)]
     if not available:continue
     first=available[0];subset=[j for j in available if j['profile']==first['profile'] and j['phase']==first['phase']][:36]
     gl=(OUT/f'gpu_{gpu}.lock').open('a')
     try:fcntl.flock(gl,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:gl.close();continue
     counter+=1;label=f'eval_gpu{gpu}_{os.getpid()}_{counter}';jp=OUT/'dispatch'/(label+'.json');atomic(jp,subset)
     p,log=launch('note_paper_v1.runner',['--jobs',str(jp)],gpu,label);active[gpu]=(p,log,gl,subset);busy.update(key(j) for j in subset)
     atomic(OUT/'dispatch'/(label+'_process.json'),dict(pid=p.pid,gpu=gpu,profile=first['profile'],jobs=len(subset),started_utc=now()))
   progress('evaluating' if active else 'waiting_for_source_or_idle_gpu',done,active);time.sleep(15)
  atomic(OUT/'ACCURACY_COMPLETE.json',dict(complete=True,jobs=2188,fingerprint=fp,worker_raw_audits=True,final_aggregate_audit_pending=True,completed_utc=now()))
  while not (OUT/'SOURCE_COMPLETE.json').exists() or 0 not in idle():
   hold();progress('waiting_for_isolated_timing',done,active);time.sleep(15)
  gl=(OUT/'gpu_0.lock').open('a');fcntl.flock(gl,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   for n in CFG['timing']['profiles']:
    while 0 not in idle():hold();progress('waiting_for_isolated_timing',done,active);time.sleep(5)
    p,log=launch('note_paper_v1.timing',['--profile',n],0,'timing_'+n);aux=(p,log)
    while p.poll() is None:hold();progress('isolated_timing',done,active,profile=n);time.sleep(5)
    log.close();aux=None;assert p.returncode==0,'Isolated timing failed'
  finally:gl.close()
  p,log=launch('note_paper_v1.report',['--require-complete'],-1,'report');aux=(p,log)
  while p.poll() is None:hold();progress('final_raw_audit',done,active);time.sleep(15)
  log.close();aux=None;assert p.returncode==0,'Final report failed'
  aggregate=json.loads((OUT/'aggregate.json').read_text());assert aggregate['complete'] and aggregate['full_raw_audit']
  atomic(OUT/'COMPLETE.json',dict(complete=True,jobs=2188,fingerprint=fp,aggregate_sha256=sha(OUT/'aggregate.json'),per_condition_sha256=sha(OUT/'per_condition.csv'),report_sha256=sha(OUT/'REPORT.md'),completed_utc=now()));progress('complete',done,active)
 except Exception as e:
  atomic(OUT/'EVAL_FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));raise
 finally:
  if aux:
   p,log=aux
   if p.poll() is None:p.terminate();p.wait(timeout=30)
   log.close()
  for p,log,gl,subset in active.values():
   if p.poll() is None:p.terminate();p.wait(timeout=30)
   log.close();gl.close()

if __name__=='__main__':main()
