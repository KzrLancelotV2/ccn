"""Correct source preparation, validate, run reusable pilot, then affected cells only."""
import fcntl,subprocess,time,traceback
from .study import *
LOG=ROOT/'logs/eata_fisher_fix_v1'

def stage(name,**kw):
    row=dict(stage=name,updated_utc=now(),**kw);atomic(OUT/'progress.json',row);print(json.dumps(row),flush=True)

def idle():
    time.sleep(5)
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
    stats={int(x.split(',')[0]):[int(v.strip()) for v in x.split(',')[1:]] for x in raw.splitlines()}
    return [g for g in CFG['candidate_gpus'] if stats[g][0]==0 and stats[g][1]<256]

def command(*args,gpu=None,logname=None):
    hold();file=LOG/(logname or ('_'.join(args)+f'_gpu{gpu}.log'))
    with file.open('a') as log:subprocess.run([sys.executable,'-u','-m','eata_fisher_fix_v1.study',*args],cwd=ROOT,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu) if gpu is not None else '-1','CUBLAS_WORKSPACE_CONFIG':':4096:8'},stdout=log,stderr=subprocess.STDOUT,check=True)

def freeze():
    if (OUT/'FROZEN.json').exists():return fingerprint()
    tc.frozen();pc.identity();mb.check_source()
    previous=pc.OUT;done=json.loads((previous/'COMPLETE.json').read_text())
    assert done['complete'] and done['report_sha256']==sha(previous/'aggregate.json')
    assert json.loads((previous/'aggregate.json').read_text())['full_raw_audit']
    files=dict(json.loads((previous/'FROZEN.json').read_text())['files'])
    paths=list(PKG.glob('*.py'))+[PKG/'protocol.json',tc.OUT/'FROZEN.json',previous/'FROZEN.json',previous/'COMPLETE.json',previous/'aggregate.json',
        tc.CAL/'splits.json',tc.CAL/'fisher.pt',mb.CAL/'fisher.pt',mb.CAL/'COMPLETE.json',
        previous/'clean/cohort.json',previous/'clean/labels_and_source.npz',previous/'clean/COHORT_VALIDATED.json']
    for p in paths:files[str(p.relative_to(ROOT))]=sha(p)
    for rel,digest in files.items():assert sha(ROOT/rel)==digest,rel
    atomic(OUT/'FROZEN.json',dict(protocol=CFG,files=files,frozen_utc=now(),target_selection=False,
        note='Original outcomes already inspected. Correction justified by source implementation, independent of corrected target accuracy. Original code/artifacts unchanged.'))
    return fingerprint()

def dispatch(js,gpus,phase):
    pending=[]
    for j in js:
        if path_for(j).exists():verify(j)
        else:pending.append(j)
    total=len(js);stage(phase,total=total,completed=total-len(pending),remaining=len(pending),gpus=gpus)
    handles=[]
    try:
        for w,gpu in enumerate(gpus):
            group=pending[w::len(gpus)]
            if not group:continue
            jp=OUT/f'{phase}_jobs_{w}.json';atomic(jp,group);log=(LOG/f'{phase}_worker_{w}.log').open('a')
            p=subprocess.Popen([sys.executable,'-u','-m','eata_fisher_fix_v1.study','--jobs',str(jp)],cwd=ROOT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'},stdout=log,stderr=subprocess.STDOUT)
            handles.append((p,log));atomic(OUT/f'worker_{w}.json',dict(pid=p.pid,gpu=gpu,phase=phase,jobs=len(group),started_utc=now()))
        while any(p.poll() is None for p,_ in handles):
            hold();assert all(p.poll() in (None,0) for p,_ in handles),'EATA repair worker failed; inspect logs'
            n=sum(path_for(j).exists() for j in js);stage(phase,total=total,completed=n,remaining=total-n,gpus=gpus);time.sleep(30)
        assert all(p.returncode==0 for p,_ in handles)
    finally:
        for p,log in handles:
            if p.poll() is None:p.terminate();p.wait(timeout=60)
            log.close()

def main():
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for p in Path('/proc').glob('[0-9]*'):
        try:a=(p/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        if b'eata_fisher_fix_v1.study' in a:raise RuntimeError(f'Surviving repair worker {p.name}; no duplication')
    atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now()))
    try:
        freeze()
        if (OUT/'COMPLETE.json').exists():
            c=json.loads((OUT/'COMPLETE.json').read_text());assert c['fingerprint']==fingerprint() and c['aggregate_sha256']==sha(OUT/'aggregate.json');return
        while True:
            hold();gpus=idle()
            if gpus:break
            stage('waiting_for_idle_gpu');time.sleep(30)
        for scope in CFG['scopes']:
            stage('source_fisher_repair',scope=scope,gpu=gpus[0]);command('--prepare',scope,gpu=gpus[0])
        gpus=idle();assert gpus,'No idle GPU after source preparation'
        for gpu in gpus:
            assert gpu in idle(),'GPU no longer free; stop before validation'
            for scope in CFG['scopes']:
                stage('source_adapter_validation',scope=scope,gpu=gpu);command('--preflight',scope,gpu=gpu)
        gpus=[g for g in gpus if g in idle()];assert gpus,'No idle validated GPU'
        dispatch(pilot_jobs(),gpus,'pilot');command('--report','--pilot',logname='pilot_report.log')
        atomic(OUT/'PILOT_COMPLETE.json',dict(complete=True,fingerprint=fingerprint(),conditions=8,aggregate_sha256=sha(OUT/'PILOT_aggregate.json'),completed_utc=now()))
        # Continue regardless of target gains: this is an implementation repair.
        gpus=[g for g in gpus if g in idle()];assert gpus,'No idle GPU after pilot'
        dispatch(jobs(),gpus,'full_affected_eata');stage('final_raw_audit');command('--report',logname='report.log')
        atomic(OUT/'COMPLETE.json',dict(complete=True,fingerprint=fingerprint(),conditions=774,aggregate_sha256=sha(OUT/'aggregate.json'),completed_utc=now()))
        stage('complete')
    except Exception as e:
        atomic(OUT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));stage('failed',error=repr(e));raise
if __name__=='__main__':main()
