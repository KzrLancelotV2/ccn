"""Finite resume-safe scheduler; only idle A100 GPUs 0/1/3, never GPU2."""
import fcntl,subprocess,sys,time,traceback
from .common import *
LOG=ROOT/'logs/transition_robustness_v1'
def stage(name,**kwargs):
    r=dict(stage=name,updated_utc=now(),**kwargs);atomic(OUT/'progress.json',r);print(json.dumps(r),flush=True)
def available():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
    stats={int(l.split(',')[0]):[int(v.strip()) for v in l.split(',')[1:]] for l in text.splitlines()}
    return [g for g in CFG['execution']['candidate_gpus'] if stats[g][0]==0 and stats[g][1]<256]
def command(module,*args,gpu=None):
    hold();name=module.rsplit('.',1)[-1]
    with (LOG/f'{name}_{gpu}.log').open('a') as log:
        subprocess.run([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu) if gpu is not None else '-1','CUBLAS_WORKSPACE_CONFIG':':4096:8'})
def freeze():
    if (OUT/'FROZEN.json').exists():return fingerprint()
    previous=ROOT/'results/cifar_focused_v1/FROZEN.json';f=json.loads(previous.read_text());files=dict(f['dependencies'])
    paths=[previous,ROOT/'results/cifar_focused_v1/COMPLETE.json']+list(PKG.glob('*.py'))+[PKG/'protocol.json',OUT/'REUSE_COMPLETE.json']
    paths+=list((OUT/'controls').glob('*/*'))+list((PKG/'reuse').glob('*'))
    for ds in CFG['datasets']:
        marker=ROOT/f'manifests/asset_{ds}_resnet20.json';m=json.loads(marker.read_text());paths.extend([marker,ROOT/'checkpoints'/m['filename']])
    for p in paths:assert p.is_file(),p;files[str(p.relative_to(ROOT))]=sha(p)
    for rel,h in files.items():assert sha(ROOT/rel)==h,rel
    atomic(OUT/'FROZEN.json',dict(protocol=CFG,files=files,frozen_utc=now(),target_transition_outcomes_seen=False,authority=CFG['authority']))
    return fingerprint()
def dispatch(js,gpus,identity):
    pending=[]
    for j in js:
        if (OUT/'conditions'/key(j)/'summary.json').exists():verify(j,identity)
        else:pending.append(j)
    handles=[]
    try:
        for i,gpu in enumerate(gpus):
            subset=pending[i::len(gpus)]
            if not subset:continue
            path=OUT/f'jobs_gpu_{gpu}.json';atomic(path,subset);log=(LOG/f'worker_gpu_{gpu}.log').open('a')
            p=subprocess.Popen([sys.executable,'-u','-m','transition_robustness_v1.runner','--jobs',str(path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
            handles.append((p,log));atomic(OUT/f'worker_process_{gpu}.json',dict(pid=p.pid,physical_gpu=gpu,jobs=len(subset),started_utc=now()))
        while any(p.poll() is None for p,_ in handles):
            hold();assert all(p.poll() in (None,0) for p,_ in handles),'Transition worker failed; inspect worker log'
            done=sum((OUT/'conditions'/key(j)/'summary.json').exists() for j in js)
            stage('continuous_streams',completed=done,total=len(js),remaining=len(js)-done,gpus=gpus);time.sleep(20)
        assert all(p.returncode==0 for p,_ in handles)
    finally:
        for p,log in handles:
            if p.poll() is None:p.terminate();p.wait(timeout=30)
            log.close()
def main():
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for p in Path('/proc').glob('[0-9]*'):
        try:args=(p/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        if b'transition_robustness_v1.runner' in args:raise RuntimeError(f'Surviving transition worker {p.name}; no duplication')
    atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now()))
    try:
        hold();locked=OUT/'PROTOCOL_LOCK.json'
        if locked.exists():assert json.loads(locked.read_text())['protocol']==CFG
        else:atomic(locked,dict(protocol=CFG,locked_utc=now(),before_transition_evaluation=True))
        if not (OUT/'REUSE_COMPLETE.json').exists():stage('reuse_audit');command('transition_robustness_v1.prepare')
        if not (OUT/'FROZEN.json').exists():
            while not available():stage('waiting_for_idle_gpu');time.sleep(30);hold()
            gpus=available()
            for gpu in gpus:
                if gpu not in available():continue
                stage('preflight',physical_gpu=gpu);command('transition_robustness_v1.runner','--preflight',gpu=gpu);time.sleep(5)
            identity=freeze()
        else:identity=fingerprint()
        if (OUT/'COMPLETE.json').exists():
            m=json.loads((OUT/'COMPLETE.json').read_text());assert m['aggregate_sha256']==sha(OUT/'aggregate.json');return
        time.sleep(5);gpus=[g for g in available() if (OUT/f'preflight_gpu_{g}.json').exists() and json.loads((OUT/f'preflight_gpu_{g}.json').read_text())['passed']]
        assert gpus,'No idle validated GPU; completed outputs preserved'
        atomic(OUT/'matrix.json',jobs());dispatch(jobs(),gpus,identity)
        stage('final_raw_audit');command('transition_robustness_v1.report','--require-complete')
        atomic(OUT/'COMPLETE.json',dict(complete=True,sequence_jobs=120,fingerprint=identity,aggregate_sha256=sha(OUT/'aggregate.json'),completed_utc=now()))
        stage('complete',completed=120,total=120)
    except Exception as e:
        atomic(OUT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));stage('failed',error=repr(e));raise
if __name__=='__main__':main()
