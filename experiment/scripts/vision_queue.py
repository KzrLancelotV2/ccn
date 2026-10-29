"""Finite image-only queue; dependency-aware, restartable, fails visibly."""
import os,json,time,sys,subprocess,fcntl,hashlib,gzip
from pathlib import Path
from execution_scope import excluded_methods,method_enabled
R=Path(__file__).resolve().parents[1];PY=str(R/'.venv/bin/python')
CFG=json.loads((R/'configs/vision_v1.json').read_text())
STATE=R/'manifests/vision_queue.json';WORK=R/'logs/vision_v1';WORK.mkdir(parents=True,exist_ok=True)
lock=(WORK/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def key(j):return '__'.join(str(j[k]) for k in ('dataset','architecture','method','corruption','severity','regime','seed'))
def load_reuse():
 p=R/'manifests/legacy_results.json.gz'
 if not p.exists():raise RuntimeError('Import audit of existing results before launching')
 with gzip.open(p,'rt',encoding='utf-8') as f:obj=json.load(f)
 return {key(r['job']):r for r in obj['rows']}
REUSED=load_reuse()

def enabled_datasets():
 p=R/'manifests/execution_scope.json'
 selected=json.loads(p.read_text())['enabled_datasets'] if p.exists() else [d['dataset'] for d in CFG['datasets']]
 if not selected or not set(selected).issubset({d['dataset'] for d in CFG['datasets']}):raise ValueError('Invalid execution scope')
 return set(selected)
def reserved_local(j):return j['dataset']=='cifar100' and j['method'] in ('tent','eata','tribe') and j['regime'] in ('shuffled','class_sorted')
def ready(name):
 p=R/'manifests'/('asset_'+name+'.json')
 return p.exists() and json.loads(p.read_text()).get('status')=='ready'
def write_state(**kw):
 row=dict(pid=os.getpid(),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),study='vision_v1',**kw)
 tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2));tmp.replace(STATE)
def has_result(j):
 if key(j) in REUSED and REUSED[key(j)]['complete_condition']:return True
 p=R/'results/vision_v1'/key(j)/'summary.json'
 if not p.exists():return False
 row=json.loads(p.read_text())
 if not row.get('complete_condition') or row['job']!=j:raise ValueError('Invalid completed condition: '+str(p))
 return True
def launch(name,argv,jobs=None):
 log=(WORK/(name+'.log')).open('a');proc=subprocess.Popen(argv,cwd=R,stdout=log,stderr=log,start_new_session=True)
 print('START',name,proc.pid,flush=True);return dict(name=name,proc=proc,log=log,jobs=jobs or [])
def exclusive(name,args):
 write_state(status='preparing',stage=name,completed=len(done),expected=len(matrix),active=[])
 task=launch(name,[PY,*args]);rc=task['proc'].wait();task['log'].close()
 if rc:raise RuntimeError(f'{name} failed; see {WORK/name}.log')

matrix=[];groups=[]
for d in CFG['datasets']:
 for corrupt,severity in [('clean',1)]+[(c,s) for c in CFG['corruptions'] for s in CFG['severities']]:
  for method in CFG['methods']+[CFG['attribution']]:
   group=[dict(**d,method=method,corruption=corrupt,severity=severity,regime=regime,seed=seed) for regime in CFG['regimes'] for seed in CFG['seeds']]
   groups.append(group);matrix.extend(group)
manifest=R/'manifests/vision_matrix.json'
encoded=json.dumps(matrix,indent=2)
if manifest.exists() and manifest.read_text()!=encoded:raise ValueError('Existing matrix differs; version a new study')
manifest.write_text(encoded)
done={key(j) for j in matrix if has_result(j)};active=[];last_report=0;started=time.time()
try:
 for dataset in ('cifar10','cifar100'):
  exclusive('validate_reuse_protocol_'+dataset,['scripts/validate_vision.py','--dataset',dataset])
 prof=R/'manifests/profile_cifar10.json'
 if not prof.exists():exclusive('profile_cifar10',['scripts/profile_vision.py'])
 capacity=json.loads(prof.read_text())['selected_concurrency']
 # Train alpha before adding TTN to the main matrix. All source samples only.
 for dataset in ('cifar10','cifar100'):
  if not (R/'checkpoints/calibration'/f'{dataset}_resnet20_ttn.pt').exists():
   exclusive('train_ttn_'+dataset,['scripts/train_ttn.py','--dataset',dataset,'--architecture','resnet20'])
  # Recheck learned TTN on the dataset, in addition to generic layer tests.
  exclusive('validate_trained_'+dataset,['scripts/validate_vision.py','--dataset',dataset])
 for dataset in ('cifar10','cifar100'):
  if not (R/'manifests'/('efficiency_'+dataset+'.json')).exists():exclusive('efficiency_'+dataset,['scripts/efficiency_vision.py','--dataset',dataset])
 image_prepared=False
 while any(key(j) not in done for j in matrix if j['dataset'] in enabled_datasets() and method_enabled(j['method'])):
  enabled=enabled_datasets()
  REUSED=load_reuse()
  done.update(k for k,r in REUSED.items() if r['complete_condition'])
  for item in list(active):
   rc=item['proc'].poll()
   if rc is None:continue
   item['log'].close();active.remove(item)
   if rc:raise RuntimeError(f"Worker {item['name']} exited {rc}; inspect log before retry")
   for j in item['jobs']:
    if not has_result(j):raise RuntimeError('Worker omitted condition '+key(j))
    done.add(key(j))
  # Reserve full GPU for ImageNet preparation and profiling, after CIFAR jobs finish.
  cifar_left=any(j['dataset'].startswith('cifar') and method_enabled(j['method']) and key(j) not in done and not reserved_local(j) for j in matrix)
  if 'imagenet' in enabled and not cifar_left and not active and ready('imagenet') and not image_prepared:
   if not (R/'manifests/calibration_imagenet_resnet50.json').exists():exclusive('calibrate_imagenet',['scripts/calibrate_imagenet.py'])
   if not (R/'checkpoints/calibration/imagenet_resnet50_ttn.pt').exists():exclusive('train_ttn_imagenet',['scripts/train_ttn.py','--dataset','imagenet','--architecture','resnet50'])
   exclusive('validate_imagenet',['scripts/validate_vision.py','--dataset','imagenet'])
   if not (R/'manifests/efficiency_imagenet.json').exists():exclusive('efficiency_imagenet',['scripts/efficiency_vision.py','--dataset','imagenet'])
   profile=R/'manifests/profile_imagenet.json'
   if not profile.exists():exclusive('profile_imagenet',['scripts/profile_vision.py','--dataset','imagenet'])
   capacity=json.loads(profile.read_text())['selected_concurrency'];image_prepared=True
  occupied={key(j) for item in active for j in item['jobs']}
  for group in groups:
   if len(active)>=capacity:break
   remaining=[j for j in group if j['dataset'] in enabled and method_enabled(j['method']) and key(j) not in done and key(j) not in occupied and not reserved_local(j)]
   if not remaining:continue
   j=remaining[0];dataset=j['dataset']
   if dataset=='imagenet':
    if not image_prepared:continue
    if j['corruption']!='clean' and not all(ready('imagenetc_'+s) for s in ('blur','digital','noise','weather')):continue
   elif j['corruption']!='clean' and not ready(dataset+'c'):continue
   name=hashlib.sha256(json.dumps(remaining).encode()).hexdigest()[:16]
   jobfile=WORK/(name+'.json');jobfile.write_text(json.dumps(remaining))
   active.append(launch(name,[PY,'scripts/run_vision.py','--jobs',str(jobfile)],remaining));occupied.update(key(j) for j in remaining)
  write_state(status='running' if active else 'waiting_for_dependencies',completed=len(done),expected=len(matrix),
   enabled_datasets=sorted(enabled),paused_datasets=sorted({d['dataset'] for d in CFG['datasets']}-enabled),
   phase_completed=sum(key(j) in done for j in matrix if j['dataset'] in enabled and method_enabled(j['method'])),phase_expected=sum(j['dataset'] in enabled and method_enabled(j['method']) for j in matrix),
   excluded_methods=sorted(excluded_methods()),
   unscheduled_missing=sum(j['dataset'] in enabled and not method_enabled(j['method']) and key(j) not in done for j in matrix),
   dataset_completed={d['dataset']:sum(j['dataset']==d['dataset'] and method_enabled(j['method']) and key(j) in done for j in matrix) for d in CFG['datasets']},
   active=[dict(pid=x['proc'].pid,name=x['name'],conditions=len(x['jobs'])) for x in active],capacity=capacity,
   device='cuda:0',elapsed_device_reservation_hours=(time.time()-started)/3600,
   reused_complete=sum(r['complete_condition'] for r in REUSED.values()),reserved_local_remaining=sum(reserved_local(j) and key(j) not in done for j in matrix),
   timing_note='One GPU device reservation wall-time, includes waits; not summed process-hours nor active compute hours')
  if time.time()-last_report>900:
   subprocess.run([PY,'scripts/report_vision.py','--execution-scope','--datasets',*sorted(enabled)],cwd=R,check=True);last_report=time.time()
  time.sleep(10 if active else 60)
 enabled=enabled_datasets();paused={d['dataset'] for d in CFG['datasets']}-enabled
 report_args=['--datasets',*sorted(enabled)] if paused else []
 subprocess.run([PY,'scripts/report_vision.py','--require-complete','--execution-scope',*report_args],cwd=R,check=True)
 report=('CIFAR_' if enabled=={'cifar10','cifar100'} else 'SCOPED_' if paused else '')+('BASELINES_' if excluded_methods() else '')+'REPORT.md'
 write_state(status='phase_complete' if paused else 'complete',completed=len(done),expected=len(matrix),
  enabled_datasets=sorted(enabled),paused_datasets=sorted(paused),excluded_methods=sorted(excluded_methods()),phase_completed=sum(key(j) in done for j in matrix if j['dataset'] in enabled and method_enabled(j['method'])),
  phase_expected=sum(j['dataset'] in enabled and method_enabled(j['method']) for j in matrix),report=str(R/'results/vision_v1'/report),active=[])
 print('VISION_PHASE_COMPLETE' if paused else 'VISION_STUDY_COMPLETE',flush=True)
except BaseException as e:
 write_state(status='needs_attention',error=repr(e),completed=len(done),expected=len(matrix),active=[dict(pid=x['proc'].pid,name=x['name']) for x in active])
 raise
