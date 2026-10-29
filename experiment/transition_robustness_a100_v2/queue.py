import fcntl,subprocess,sys,time,traceback,shutil
from .common import *
LOG=ROOT/'logs/transition_robustness_a100_v2'
def stage(name,**kw):
 r=dict(stage=name,amendment='a100_reference_v2',updated_utc=now(),**kw);atomic(OUT/'progress.json',r);print(json.dumps(r),flush=True)
def available():
 text=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
 stats={int(l.split(',')[0]):[int(x.strip()) for x in l.split(',')[1:]] for l in text.splitlines()}
 return [g for g in [0,1,3] if stats[g][0]==0 and stats[g][1]<256]
def create_lock(gpus):
 if (AMEND/'LOCK.json').exists():return fingerprint()
 original=old.fingerprint();preserved={};files={};kept=[]
 for j in jobs():
  d=OUT/'conditions'/key(j)
  if (d/'summary.json').exists():
   old.verify(j,original);kept.append(key(j))
   for f in [d/'summary.json',d/'predictions.npz']:preserved[str(f.relative_to(ROOT))]=sha(f)
 assert len(kept)==45 and all(k.endswith(('ccn_bundle','unmix_tns')) for k in kept),'Unexpected completed scope; inspect before amendment'
 paths=list(PKG.glob('*.py'))+[PKG/'amendment.json']
 # Freeze original gradient factory and its scientific source dependencies too.
 migration=ROOT/'reference/native_migration'
 manifest=json.loads((migration/'outputs/research/results/gradient_baselines_native_v2/run_manifest.json').read_text())
 paths += [migration/rel for rel in manifest['implementation_sha256']]
 paths += list((migration/'outputs/research/results').glob('fisher_cifar*_resnet20.pt'))
 for f in paths:assert f.is_file(),f;files[str(f.relative_to(ROOT))]=sha(f)
 f=dict(amendment=json.loads((PKG/'amendment.json').read_text()),created_utc=now(),original_fingerprint=original,files=files,preserved_files=preserved,preserved_jobs=kept,owners={case_key(j):gpus[i%len(gpus)] for i,j in enumerate(cases())},gpus=gpus,original_protocol=CFG)
 atomic(AMEND/'LOCK.json',f);return fingerprint()
def main():
 AMEND.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
 handle=(OUT/'queue.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for p in Path('/proc').glob('[0-9]*'):
  try:args=(p/'cmdline').read_bytes().split(b'\0')
  except OSError:continue
  assert not any(n in args for n in [b'transition_robustness_v1.runner',b'transition_robustness_a100_v2.worker']),'Surviving worker; no duplication'
 for n in ['FAILURE.json','progress.json','queue_owner.json']:
  src=OUT/n;dst=AMEND/('historical_'+n)
  if src.exists() and not dst.exists():shutil.copy2(src,dst)
 atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now(),module='transition_robustness_a100_v2.queue'))
 processes=[]
 try:
  hold();gpus=available();assert gpus,'No free GPU; no work started'
  stage('auditing_preserved_results');identity=create_lock(gpus);f=lock()
  for j in jobs():
   if (OUT/'conditions'/key(j)/'summary.json').exists():verify(j,identity)
  if (OUT/'COMPLETE.json').exists():
   marker=json.loads((OUT/'COMPLETE.json').read_text());assert marker['fingerprint']==identity and marker['aggregate_sha256']==sha(OUT/'aggregate.json');return
  assert set(f['gpus']).issubset(available()),'An assigned GPU is busy; preserve routing and retry later'
  residual=[j for j in jobs() if j['group'] not in GRAD and not (OUT/'conditions'/key(j)/'summary.json').exists()]
  for i,gpu in enumerate(f['gpus']):
   assigned=dict(cases=[j for j in cases() if f['owners'][case_key(j)]==gpu],residual_jobs=residual[i::len(f['gpus'])])
   path=AMEND/f'assignments_gpu_{gpu}.json';atomic(path,assigned);log=(LOG/f'worker_{gpu}.log').open('a')
   proc=subprocess.Popen([sys.executable,'-u','-m','transition_robustness_a100_v2.worker','--assignments',str(path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
   processes.append((proc,log));atomic(AMEND/f'worker_{gpu}.json',dict(pid=proc.pid,physical_gpu=gpu,started_utc=now()))
  while any(p.poll() is None for p,_ in processes):
   hold();assert all(p.poll() in (None,0) for p,_ in processes),'Amended worker failed; inspect logs, preserve exact gates'
   completed=sum((OUT/'conditions'/key(j)/'summary.json').exists() for j in jobs());refs=len(list((AMEND/'reset_controls').glob('*/*/summary.json')))
   stage('a100_references_and_continuous_streams',completed=completed,total=120,remaining=120-completed,reused=45,reset_references=refs,reset_references_total=180,gpus=f['gpus']);time.sleep(10)
  assert all(p.returncode==0 for p,_ in processes)
  stage('final_raw_audit')
  subprocess.run([sys.executable,'-m','transition_robustness_a100_v2.report','--require-complete'],cwd=ROOT,check=True)
  atomic(OUT/'COMPLETE.json',dict(complete=True,sequence_jobs=120,reset_references=180,reused_sequence_jobs=45,fingerprint=identity,original_fingerprint=f['original_fingerprint'],aggregate_sha256=sha(OUT/'aggregate.json'),completed_utc=now()))
  atomic(AMEND/'COMPLETE.json',dict(complete=True,fingerprint=identity,completed_utc=now()))
  stage('complete',completed=120,total=120,reused=45,reset_references=180)
 except Exception as e:
  atomic(AMEND/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));stage('failed',error=repr(e));raise
 finally:
  for p,log in processes:
   if p.poll() is None:p.terminate();p.wait(timeout=30)
   log.close()
if __name__=='__main__':main()
