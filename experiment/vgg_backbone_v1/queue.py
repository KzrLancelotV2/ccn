"""Finite additional-backbone study. One worker per currently idle permitted A100."""
import fcntl,subprocess,sys,time,traceback
from .common import *
LOG=ROOT/'logs/vgg_backbone_v1'

def stage(name,**kw):
    row=dict(stage=name,updated_utc=now(),**kw);atomic(OUT/'progress.json',row);print(json.dumps(row),flush=True)

def available_gpus():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
    stats={int(line.split(',')[0]):[int(v.strip()) for v in line.split(',')[1:]] for line in raw.splitlines()}
    return [g for g in CFG['candidate_gpus'] if stats[g][0]==0 and stats[g][1]<256]

def command(module,*args,gpu=None):
    preflight_hold()
    name=module.rsplit('.',1)[-1]+'_'+('_'.join(args) or 'main')+f'_gpu{gpu}.log'
    with (LOG/name).open('a') as log:
        subprocess.run([sys.executable,'-u','-m',module,*args],cwd=ROOT,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu) if gpu is not None else '-1','CUBLAS_WORKSPACE_CONFIG':':4096:8'},stdout=log,stderr=subprocess.STDOUT,check=True)

def freeze():
    if (OUT/'FROZEN.json').exists():return identity()
    previous=ROOT/'results/paper_followup_v1'
    done=json.loads((previous/'COMPLETE.json').read_text())
    assert done['complete'] and done['fingerprint']==sha(previous/'FROZEN.json')
    assert done['report_sha256']==sha(previous/'aggregate.json')
    agg=json.loads((previous/'aggregate.json').read_text());assert agg['full_raw_audit']
    inherited=json.loads((previous/'FROZEN.json').read_text())['files']
    for rel,digest in inherited.items():assert sha(ROOT/rel)==digest,rel
    from .asset import ASSET,MODULE
    paths=list(PKG.glob('*.py'))+[PKG/'protocol.json',ASSET,MODULE,OUT/'model_asset.json',OUT/'model_cpu_check.json',previous/'FROZEN.json',previous/'COMPLETE.json']
    files=dict(inherited);files.update({str(p.relative_to(ROOT)):sha(p) for p in paths})
    atomic(OUT/'FROZEN.json',dict(protocol=CFG,files=files,frozen_utc=now(),before_vgg_target_results=True,
        note='Exploratory additional architecture selected after MobileNet results; historical results preserved. Source-only Fisher order corrected for this study.'))
    return identity()

def dispatch(gpus):
    jobs=backbone_jobs();pending=[]
    for j in jobs:
        path=path_for('backbone',j)
        if path.exists():verify(path,identity())
        else:pending.append(j)
    handles=[];stage('vgg_benchmark',total=len(jobs),completed=len(jobs)-len(pending),remaining=len(pending),gpus=gpus)
    try:
        for w,gpu in enumerate(gpus):
            group=pending[w::len(gpus)]
            if not group:continue
            jp=OUT/f'jobs_{w}.json';atomic(jp,group);log=(LOG/f'worker_{w}.log').open('a')
            p=subprocess.Popen([sys.executable,'-u','-m','vgg_backbone_v1.backbone','--jobs',str(jp)],cwd=ROOT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'},stdout=log,stderr=subprocess.STDOUT)
            handles.append((p,log));atomic(OUT/f'worker_{w}.json',dict(pid=p.pid,gpu=gpu,jobs=len(group),started_utc=now()))
        while any(p.poll() is None for p,_ in handles):
            preflight_hold();assert all(p.poll() in (None,0) for p,_ in handles),'Worker failure; inspect worker logs'
            complete=sum(path_for('backbone',j).exists() for j in jobs)
            stage('vgg_benchmark',total=len(jobs),completed=complete,remaining=len(jobs)-complete,gpus=gpus)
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
        if b'vgg_backbone_v1.backbone' in args:raise RuntimeError(f'Surviving worker {p.name}; do not duplicate')
    atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now(),authorization_client_date='2026-10-26'))
    try:
        if (OUT/'COMPLETE.json').exists():
            done=json.loads((OUT/'COMPLETE.json').read_text());assert done['fingerprint']==identity() and done['aggregate_sha256']==sha(OUT/'aggregate.json');return
        if not (OUT/'FROZEN.json').exists():
            stage('asset_download_and_cpu_verification');command('vgg_backbone_v1.asset');freeze()
        else:identity()
        while True:
            preflight_hold();gpus=available_gpus()
            if gpus:break
            stage('waiting_for_free_gpu');time.sleep(30)
        stage('vgg_source_preparation',gpu=gpus[0]);command('vgg_backbone_v1.backbone','--prepare',gpu=gpus[0])
        # Preparation exits before sampling availability again. Never touch GPU2.
        gpus=available_gpus()
        if not gpus:raise RuntimeError('No idle authorized GPU after preparation')
        validated=[]
        for gpu in gpus:
            if gpu not in available_gpus():continue
            stage('vgg_source_port_validation',gpu=gpu);command('vgg_backbone_v1.backbone','--preflight',gpu=gpu);validated.append(gpu)
        gpus=[g for g in validated if g in available_gpus()]
        assert gpus,'No idle validated GPU'
        dispatch(gpus);stage('raw_audit_and_reporting');command('vgg_backbone_v1.report')
        atomic(OUT/'COMPLETE.json',dict(complete=True,completed_utc=now(),fingerprint=identity(),aggregate_sha256=sha(OUT/'aggregate.json')))
        stage('complete')
    except Exception as e:
        atomic(OUT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));stage('failed',error=repr(e));raise
if __name__=='__main__':main()
