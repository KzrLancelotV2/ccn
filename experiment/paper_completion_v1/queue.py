"""Wait for NOTE, then run the bounded study on free authorized A100s only."""
import fcntl,subprocess,time,traceback
from .common import *

def idle():
 s=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
 return [v[0] for line in s.splitlines() if (v:=[int(x.strip()) for x in line.split(',')])[0] in CFG['execution']['gpus'] and v[1]==0 and v[2]<256]

def freeze():
 path=OUT/'FROZEN.json'
 if path.exists():return identity()
 preflight=OUT/'CPU_PREFLIGHT.json';m=json.loads(preflight.read_text());assert m['passed'] and m['protocol_sha256']==sha(PKG/'protocol.json')
 files=list(PKG.glob('*.py'))+[PKG/'protocol.json',preflight]
 for package in ['src','note_paper_v1','note_cifar10_v1','transition_robustness_v1','transition_robustness_a100_v2','cifar_focused_v1']:
  files+=list((ROOT/package).glob('*.py'))+list((ROOT/package).glob('protocol.json'))
 files+=list((ARCHIVE/'outputs/research').glob('*.py'))+[ARCHIVE/'config.json']+list((ARCHIVE/'outputs/research/results').glob('prototypes_cifar*_resnet20.pt'))
 files+=[ROOT/p for p in ['results/note_paper_v1/SOURCE_FROZEN.json','results/note_paper_v1/EVAL_FROZEN.json','results/cifar_focused_v1/aggregate.json','results/transition_robustness_v1/COMPLETE.json','results/transition_robustness_v1/a100_reference_amendment_v2/LOCK.json','configs/vision_v1.json']]
 # Freeze completed control summaries; raw hashes are checked when consumed.
 files+=list((ROOT/'results/transition_robustness_v1/controls').glob('*/summary.json'))
 files+=list((ROOT/'results/transition_robustness_v1/a100_reference_amendment_v2/reset_controls').glob('*/*/summary.json'))
 for j in jobs():
  if j['phase']=='mixed':continue
  v=1 if j['corruption']=='clean' else 5;k=f"{j['dataset']}__resnet20__{j['corruption']}__{v}__{j['regime']}__{j['seed']}"
  files += [ROOT/'results/ccn_final_output_v1'/phase/k/'summary.json' for phase in ['primary','ablations']]
 # Existing upstream implementations and fitted assets used by the frozen baseline factory.
 for folder in ['tent','EATA','TRIBE','unmixtns','pytorch-cifar-models','NOTE']:
  files+=list((ROOT/'third_party'/folder).rglob('*.py'))
 files+=list((ARCHIVE/'outputs/research/vendor').rglob('*.py'))+list((ARCHIVE/'work/downloads').glob('cifar*_resnet20.pt'))+list((ARCHIVE/'work/third_party').rglob('*.py'))
 files+=list((ROOT/'checkpoints/calibration').glob('cifar*_resnet20*.pt'))+list((ROOT/'checkpoints').glob('cifar*_resnet20*.pt'))
 files+=[ROOT/'manifests'/f'asset_{n}.json' for n in ['cifar10','cifar100','cifar10c','cifar100c']]
 files=sorted(set(files));assert all(p.is_file() for p in files)
 import torch
 atomic(path,dict(protocol=CFG,before_new_target_evaluation=True,created_utc=now(),environment=dict(python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version()),files={str(p.relative_to(ROOT)):sha(p) for p in files}));return identity()

def status(stage,done,active,**kw):
 atomic(OUT/'progress.json',dict(stage=stage,completed=len(done),expected=328,source_preparations=sum((OUT/'source'/d/'COMPLETE.json').exists() for d in CFG['datasets']),active={str(g):dict(pid=v[0].pid,phase=v[3],jobs=len(v[4])) for g,v in active.items()},updated_utc=now(),**kw))

def launch(module,args,gpu,label):
 log=(LOG/(label+'.log')).open('a');p=subprocess.Popen([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'});return p,log

def main():
 OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True);ql=(OUT/'queue.lock').open('a');fcntl.flock(ql,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for p in Path('/proc').glob('[0-9]*'):
  try:a=(p/'cmdline').read_bytes().split(b'\0')
  except OSError:continue
  assert not any(x in a for x in [b'paper_completion_v1.prepare',b'paper_completion_v1.runner',b'paper_completion_v1.mixed']),'Surviving paper-completion worker '+p.name
 atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now()));active={};done=set();aux=None
 try:
  fp=freeze();atomic(OUT/'matrix.json',jobs())
  if (OUT/'COMPLETE.json').exists():m=json.loads((OUT/'COMPLETE.json').read_text());assert m['aggregate_sha256']==sha(OUT/'aggregate.json') and m['fingerprint']==fp;return
  note=ROOT/'results/note_paper_v1'
  while not (note/'COMPLETE.json').exists():
   hold();status('queued_after_NOTE_including_timing',done,active,note_failure=(note/'EVAL_FAILURE.json').exists() or (note/'SOURCE_FAILURE.json').exists());time.sleep(30)
  nm=json.loads((note/'COMPLETE.json').read_text());assert nm['complete'] and nm['aggregate_sha256']==sha(note/'aggregate.json')
  from note_paper_v1.common import source_complete,eval_identity
  assert nm['fingerprint']==eval_identity();dep=dict(note_complete_sha256=sha(note/'COMPLETE.json'),source_models={d:source_complete(d+'_resnet20')['model_sha256'] for d in CFG['datasets']})
  if (OUT/'NOTE_DEPENDENCY.json').exists():assert json.loads((OUT/'NOTE_DEPENDENCY.json').read_text())==dep
  else:atomic(OUT/'NOTE_DEPENDENCY.json',dep)
  for j in jobs():
   if (directory(j)/'summary.json').exists():verify(j,fp,True);done.add(key(j))
  pending_preps=[d for d in CFG['datasets'] if not (OUT/'source'/d/'COMPLETE.json').exists()];counter=0
  while len(done)<328 or active or pending_preps:
   hold()
   for gpu,(p,log,gl,phase,subset) in list(active.items()):
    if p.poll() is not None:
     assert p.returncode==0,f'Worker failed GPU{gpu}/{phase}; inspect logs'
     if phase=='prepare':source_record(subset[0])
     else:
      for j in subset:verify(j,fp);done.add(key(j))
     log.close();gl.close();del active[gpu]
   busy={key(j) for v in active.values() if v[3]!='prepare' for j in v[4]}
   for gpu in idle():
    if gpu in active:continue
    available=[j for j in jobs() if key(j) not in done and key(j) not in busy and (j['phase']!='moment_budget' or (OUT/'source'/j['dataset']/'COMPLETE.json').exists())]
    if not pending_preps and not available:continue
    gl=(note/f'gpu_{gpu}.lock').open('a')
    try:fcntl.flock(gl,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:gl.close();continue
    counter+=1;label=f'worker_gpu{gpu}_{os.getpid()}_{counter}'
    if pending_preps:
     ds=pending_preps.pop(0);phase='prepare';subset=[ds];module='paper_completion_v1.prepare';args=['--dataset',ds]
    else:
     first=available[0];phase=first['phase'];subset=[j for j in available if j['phase']==phase and j['dataset']==first['dataset']][:12];path=OUT/'dispatch'/(label+'.json');atomic(path,subset);module='paper_completion_v1.mixed' if phase=='mixed' else 'paper_completion_v1.runner';args=['--jobs',str(path)];busy.update(key(j) for j in subset)
    p,log=launch(module,args,gpu,label);active[gpu]=(p,log,gl,phase,subset);atomic(OUT/'dispatch'/(label+'_process.json'),dict(pid=p.pid,physical_gpu=gpu,phase=phase,jobs=len(subset),started_utc=now()))
   status('running',done,active);time.sleep(15)
  p,log=launch('paper_completion_v1.report',['--require-complete'],-1,'report');aux=(p,log)
  while p.poll() is None:hold();status('final_raw_audit',done,active);time.sleep(15)
  log.close();aux=None;assert p.returncode==0,'Final report failed';m=json.loads((OUT/'aggregate.json').read_text());assert m['complete']
  atomic(OUT/'COMPLETE.json',dict(complete=True,jobs=328,source_preparations=2,fingerprint=fp,aggregate_sha256=sha(OUT/'aggregate.json'),per_condition_sha256=sha(OUT/'per_condition.csv'),report_sha256=sha(OUT/'REPORT.md'),completed_utc=now()));status('complete',done,active)
 except Exception as e:atomic(OUT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));raise
 finally:
  if aux:
   p,log=aux
   if p.poll() is None:p.terminate();p.wait(timeout=30)
   log.close()
  for p,log,gl,phase,subset in active.values():
   if p.poll() is None:p.terminate();p.wait(timeout=30)
   log.close();gl.close()

if __name__=='__main__':main()
