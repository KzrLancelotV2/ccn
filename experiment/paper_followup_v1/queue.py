"""Durable CPU waiter; no GPU child may start before audited Tiny completion."""
import fcntl,subprocess,sys,time,traceback
from .common import *
LOG=ROOT/'logs/paper_followup_v1'

def stage(name,**kw):
    row=dict(stage=name,updated_utc=now(),**kw);atomic(OUT/'progress.json',row);print(json.dumps(row),flush=True)
def active_tiny():
    matches=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:
            stat=(p/'stat').read_text().rsplit(')',1)[1].split()
            if stat[0]=='Z':continue
            args=(p/'cmdline').read_bytes().split(b'\0')
        except (OSError,ProcessLookupError):continue
        if any(x in args for x in [b'tiny_v1.benchmark',b'tiny_v1.train_ttn',b'tiny_v1.validate']) or any(x.endswith(b'/resume_tiny_overnight.py') or x==b'scripts/resume_tiny_overnight.py' for x in args):matches.append(int(p.name))
    return matches
def dependency_ready():
    root=ROOT/'results/tiny_v1';p=root/'CORRUPTION_COMPLETE.json'
    if not p.exists():return False
    r=json.loads(p.read_text());assert r['complete'] and r['scope']=='corruptions_only' and r['conditions']==6750
    assert r['fingerprint']==sha(root/'FROZEN.json') and r['aggregate_sha256']==sha(root/'CORRUPTION_aggregate.json')
    a=json.loads((root/'CORRUPTION_aggregate.json').read_text());assert a['complete'] and a['full_raw_audit'] and a['completed']==6750
    return not active_tiny()
def available_gpus():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
    stats={int(line.split(',')[0]):[int(v.strip()) for v in line.split(',')[1:]] for line in out.splitlines()}
    return [g for g in CFG['candidate_gpus'] if stats[g][0]==0 and stats[g][1]<256]
def wait_dependency():
    stage('queued_behind_tiny',dependency='tiny_v1/CORRUPTION_COMPLETE.json plus GPU worker exit',gpu_work_started=False)
    while not dependency_ready():
        preflight_hold()
        failures=[ROOT/'results/tiny_v1/overnight_resume'/n for n in ['FAILURE.json','PREPARATION_FAILURE.json']]
        if any(p.exists() for p in failures):raise RuntimeError('Tiny predecessor failed; follow-up remains blocked, no GPU work dispatched')
        time.sleep(60)
    while True:
        preflight_hold();gpus=available_gpus()
        if gpus:return gpus
        stage('waiting_for_free_gpu',candidate_gpus=CFG['candidate_gpus']);time.sleep(60)
def command(module,*args,gpu=None):
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu) if gpu is not None else '-1','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    file=LOG/(module.rsplit('.',1)[-1]+'_'+('_'.join(args) or 'main').replace('/','_')+f'_gpu{gpu}.log')
    with file.open('a') as log:subprocess.run([sys.executable,'-u','-m',module,*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
def freeze():
    if (OUT/'FROZEN.json').exists():return identity()
    # Do not mutate any prior scientific package or its execution settings.
    paths=list(PKG.glob('*.py'))+[PKG/'protocol.json',OUT/'model_asset.json',OUT/'model_cpu_check.json']
    focused=json.loads((ROOT/'results/cifar_focused_v1/FROZEN.json').read_text())
    for rel,d in focused['dependencies'].items():assert sha(ROOT/rel)==d,rel;paths.append(ROOT/rel)
    from .asset import ASSET,MODULE
    paths.extend([ASSET,MODULE,ROOT/'results/cifar_focused_v1/FROZEN.json',ROOT/'results/cifar_focused_v1/COMPLETE.json',ROOT/'results/tiny_v1/FROZEN.json',ROOT/'results/tiny_v1/CORRUPTION_COMPLETE.json'])
    old=json.loads((ROOT/'results/tiny_v1/FROZEN.json').read_text())
    for rel,d in old['code'].items():assert sha(ROOT/rel)==d,rel;paths.append(ROOT/rel)
    paths+=list((ROOT/'results/tiny_v1/source').glob('*.pt'))
    paths+=[ROOT/'results/tiny_v1/released_checkpoint_parity.json',ROOT/'results/tiny_v1/released_checkpoint_parity.npz']
    atomic(OUT/'FROZEN.json',dict(protocol=CFG,files={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))},
           frozen_utc=now(),before_followup_target_results=True,note='Existing CIFAR inspected during development; MobileNet recipe frozen before its target comparisons. Tiny official clean is an independent cohort.'))
    return identity()
def dispatch(phase,module,jobs,gpus):
    pending=[]
    for j in jobs:
        if phase=='mechanism':
            p=OUT/'mechanism/features'/key(j)/'summary.json'
            if p.exists():
                r=json.loads(p.read_text());assert r['fingerprint']==identity() and r['raw_sha256']==sha(p.parent/'moments.npz')
            else:pending.append(j)
        else:
            p=path_for(phase,j)
            if p.exists():verify(p,identity())
            else:pending.append(j)
    if not pending:return
    handles=[];stage(phase,total=len(jobs),remaining=len(pending),gpus=gpus)
    try:
        for w,gpu in enumerate(gpus):
            group=pending[w::len(gpus)]
            if not group:continue
            jp=OUT/f'jobs_{phase}_{w}.json';atomic(jp,group);log=(LOG/f'{phase}_{w}.log').open('a')
            p=subprocess.Popen([sys.executable,'-u','-m',module,'--jobs',str(jp)],cwd=ROOT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'},stdout=log,stderr=subprocess.STDOUT)
            handles.append((p,log));atomic(OUT/f'worker_{w}.json',dict(pid=p.pid,gpu=gpu,phase=phase,jobs=len(group),started_utc=now()))
        while any(p.poll() is None for p,_ in handles):
            preflight_hold();assert all(p.poll() in (None,0) for p,_ in handles),'Follow-up worker failed; inspect log'
            time.sleep(30)
        assert all(p.returncode==0 for p,_ in handles)
    finally:
        for p,log in handles:
            if p.poll() is None:p.terminate();p.wait(timeout=60)
            log.close()
def main():
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for p in Path('/proc').glob('[0-9]*'):
        try:args=(p/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        if any(m in args for m in [b'paper_followup_v1.clean',b'paper_followup_v1.backbone',b'paper_followup_v1.mechanism']):raise RuntimeError(f'Surviving worker {p.name}; do not duplicate')
    atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now(),authorization_client_date='2026-10-26'))
    try:
        gpus=wait_dependency();stage('dependency_complete',gpus=gpus);freeze()
        stage('clean_cohort_validation',gpu=gpus[0]);command('paper_followup_v1.clean','--prepare',gpu=gpus[0])
        dispatch('clean','paper_followup_v1.clean',clean_jobs(),gpus)
        stage('prior_analysis_from_saved_results');command('paper_followup_v1.mechanism','--prior')
        dispatch('mechanism','paper_followup_v1.mechanism',feature_jobs(),gpus)
        stage('mobilenet_source_preparation',gpu=gpus[0]);command('paper_followup_v1.backbone','--prepare',gpu=gpus[0])
        for gpu in gpus:
            stage('mobilenet_port_validation',gpu=gpu);command('paper_followup_v1.backbone','--preflight',gpu=gpu)
        dispatch('backbone','paper_followup_v1.backbone',backbone_jobs(),gpus)
        stage('existing_cifar_supplement_from_saved_results');command('paper_followup_v1.supplement')
        stage('raw_audit_and_reporting');command('paper_followup_v1.report')
        atomic(OUT/'COMPLETE.json',dict(complete=True,completed_utc=now(),fingerprint=identity(),report_sha256=sha(OUT/'aggregate.json')))
        stage('complete')
    except Exception as e:
        atomic(OUT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));stage('failed',error=repr(e));raise
if __name__=='__main__':main()
