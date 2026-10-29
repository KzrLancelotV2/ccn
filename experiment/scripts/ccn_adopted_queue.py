"""Finite queue: adopted CCN first, attribution/ablations second, then resume baselines."""
import os,sys,json,time,subprocess,fcntl,signal,datetime,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];M=R/'reference/ccn_final_output_v1';OUT=R/'results/ccn_final_output_v1';LOG=R/'logs/ccn_final_output_v1';LOG.mkdir(exist_ok=True)
PY=str(R/'.venv/bin/python');cfg=json.loads((M/'config.json').read_text());STATE=R/'manifests/ccn_final_output_queue.json'
lock=(LOG/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(path,obj):
 t=path.with_suffix('.pending.json');t.write_text(json.dumps(obj,indent=2));t.replace(path)
def key(j):return '__'.join(str(j[k]) for k in ['dataset','architecture','corruption','severity','regime','seed'])
groups=[]
for model in cfg['models']:
 for corruption,severity in [('clean',1)]+[(c,s) for c in cfg['corruptions'] for s in cfg['severities']]:
  groups.append([dict(**model,corruption=corruption,severity=severity,regime=regime,seed=seed) for regime in cfg['regimes'] for seed in cfg['seeds']])
matrix=[j for g in groups for j in g];assert len(matrix)==1368
matrixpath=R/'manifests/ccn_final_output_matrix.json';encoded=json.dumps(matrix,indent=2)
if matrixpath.exists():assert matrixpath.read_text()==encoded
else:matrixpath.write_text(encoded)
pausepath=R/'manifests/ccn_priority_baseline_pause.json'
active=[];phase='preflight';error=None;owned=[]
def process_identity(pid):
 p=Path('/proc')/str(pid)
 try:return dict(pid=pid,start_ticks=(p/'stat').read_text().split()[21],cmdline=(p/'cmdline').read_bytes().decode().replace(chr(0),' '))
 except (FileNotFoundError,ProcessLookupError):return None
def same_process(r):
 v=process_identity(r['pid']);return bool(v and v['start_ticks']==r['start_ticks'] and v['cmdline']==r['cmdline'])
def write(status,**extra):
 counts={p:sum((OUT/p/key(j)/'summary.json').exists() for j in matrix) for p in ['primary','ablations']}
 atomic(STATE,dict(status=status,pid=os.getpid(),phase=phase,counts=counts,expected_per_phase=1368,main_before_ablations=True,device='cuda:0',capacity=4,local_pilot_reuse=64,
  active=[dict(pid=x['proc'].pid,jobs=len(x['jobs']),name=x['name']) for x in active],paused_baseline_pids=[r['pid'] for r in owned],updated_utc=now(),**extra))
def suspend_baselines():
 global owned
 if pausepath.exists():
  old=json.loads(pausepath.read_text());owned=[r for r in old['processes'] if same_process(r)]
  assert old['status'] in ['suspended_for_adopted_ccn','resumed_after_ccn','resumed_after_failure']
 else:
  for pid,marker in [(19269,'scripts/vision_queue.py'),(85999,'scripts/run_migrated_native.py')]:
   r=process_identity(pid)
   if r:
    assert marker in r['cmdline'],r;owned.append(r)
  # Main queue is waiting only on the migrated native owner, with no live children.
  legacy=json.loads((R/'manifests/vision_queue.json').read_text());assert not legacy.get('active'), 'Drain current baseline workers before priority launch'
 for r in owned:
  if same_process(r):os.kill(r['pid'],signal.SIGSTOP)
 atomic(pausepath,dict(status='suspended_for_adopted_ccn',processes=owned,created_utc=now(),reason='User prioritizes adopted CCN, then ablations; in-memory baseline work preserved',resume_after='both new phases or a new-queue failure'))
def resume_baselines(failed=False):
 resumed=[]
 for r in owned:
  if same_process(r):os.kill(r['pid'],signal.SIGCONT);resumed.append(r['pid'])
 if owned:atomic(pausepath,dict(status='resumed_after_failure' if failed else 'resumed_after_ccn',processes=owned,resumed=resumed,resumed_utc=now()))
def done(phase,j):
 p=OUT/phase/key(j)/'summary.json'
 if not p.exists():return False
 r=json.loads(p.read_text());assert r['job']==j and r['complete'];return True
try:
 suspend_baselines();write('preflight')
 with (LOG/'preflight.log').open('a') as f:
  subprocess.run([PY,'-u','scripts/run_ccn_adopted.py','--preflight'],cwd=R,stdout=f,stderr=f,check=True)
 for phase in ['primary','ablations']:
  if phase=='ablations':assert all(done('primary',j) for j in matrix)
  while not all(done(phase,j) for j in matrix):
   for x in list(active):
    code=x['proc'].poll()
    if code is None:continue
    x['log'].close();active.remove(x)
    if code:raise RuntimeError(f"{x['name']} exited {code}")
    assert all(done(phase,j) for j in x['jobs'])
   occupied={key(j) for x in active for j in x['jobs']}
   for group in groups:
    if len(active)>=4:break
    jobs=[j for j in group if not done(phase,j) and key(j) not in occupied]
    if not jobs:continue
    name=phase+'_'+hashlib.sha256(json.dumps(jobs).encode()).hexdigest()[:14];jp=LOG/(name+'.json');jp.write_text(json.dumps(jobs));f=(LOG/(name+'.log')).open('a')
    proc=subprocess.Popen([PY,'-u','scripts/run_ccn_adopted.py','--phase',phase,'--jobs',str(jp)],cwd=R,stdout=f,stderr=f,start_new_session=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0'})
    active.append(dict(name=name,proc=proc,log=f,jobs=jobs));occupied.update(key(j) for j in jobs)
   write('running');time.sleep(8)
  for x in active:
   assert x['proc'].wait()==0;x['log'].close()
  active=[]
  atomic(OUT/(phase.upper()+'_COMPLETE.json'),dict(phase=phase,conditions=1368,completed_utc=now()))
  if phase=='primary':
   subprocess.run([PY,'scripts/report_ccn_adopted.py'],cwd=R,check=True)
   for name in ['REPORT.md','aggregate.json']:
    (OUT/('PRIMARY_'+name)).write_bytes((OUT/name).read_bytes())
 phase='audit';write('auditing')
 subprocess.run([PY,'scripts/report_ccn_adopted.py','--require-complete'],cwd=R,check=True)
 phase='complete';resume_baselines();write('complete',report=str(OUT/'REPORT.md'))
except BaseException as e:
 error=repr(e)
 # Stop dispatching; let already launched condition groups save their work.
 for x in active:
  x['proc'].wait();x['log'].close()
 active=[];resume_baselines(True);write('needs_attention',error=error);raise
