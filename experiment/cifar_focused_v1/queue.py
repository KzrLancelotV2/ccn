"""Finite two-GPU queue, then isolated timing and mandatory full raw-file audit."""
import fcntl,json,os,subprocess,sys,time,traceback
from .common import *
LOG=ROOT/'logs/cifar_focused_v1'

def stage(name,**kw):
    row=dict(stage=name,updated_utc=now(),**kw);atomic(OUT/'progress.json',row);print(json.dumps(row),flush=True)
def command(module,*args,gpu=0):
    log=LOG/(module.rsplit('.',1)[-1]+'_'+('_'.join(args) or 'main')+f'_gpu{gpu}.log')
    with log.open('a') as f:subprocess.run([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
def stop_check():
    if (OUT/'USER_HOLD.json').exists():raise RuntimeError('Focused user hold active')
def freeze():
    if (OUT/'FROZEN.json').exists():return frozen()
    assert not list((OUT/'conditions').glob('*/summary.json'))
    deps={}
    paths=[ARCHIVE/'config.json',ARCHIVE/'package_manifest.json']+list((ARCHIVE/'outputs/research').glob('*.py'))+list((ARCHIVE/'outputs/research/vendor').glob('*.py'))
    paths+=list((ROOT/'src').glob('*.py'))+[ROOT/'configs/vision_v1.json']
    for name in ('tent','EATA','TRIBE','unmixtns','pytorch-cifar-models'):paths+=list((ROOT/'third_party'/name).rglob('*.py'))
    for ds in CFG['datasets']:
        paths.extend([ARCHIVE/f'outputs/research/results/prototypes_{ds}_resnet20.pt',ARCHIVE/f'work/downloads/{ds}_resnet20.pt',ROOT/f'checkpoints/calibration/{ds}_resnet20_ttn.pt',ROOT/f'checkpoints/calibration/{ds}_resnet20_legacy_fisher.pt'])
    paths+=[PKG/'reuse/manifest.json']
    for p in paths:assert p.is_file(),p;deps[str(p.relative_to(ROOT))]=sha(p)
    for gpu in CFG['execution']['gpus']:assert json.loads((OUT/f'preflight_gpu_{gpu}.json').read_text())['passed']
    atomic(OUT/'FROZEN.json',dict(study=CFG['study'],frozen_utc=now(),code=code_hashes(),dependencies=deps,protocol=CFG,maximum_accuracy_rows=1152,
          authority='User approved focused three-seed core/one-seed sensitivity plan and explicitly retained fixed alpha .5; implementation authorized.',
          limitations='Post-hoc CIFAR development; no Tiny tuning, no target-based alpha selection.'))
    return frozen()

def audit_reuse():
    from .runner import data,cached
    rows=[]
    for j in matrix():
        if j['phase']!='core':continue
        x,y,ids=data(j);a,extra,provenance=cached(j,ids,y)
        rows.append(dict(job=j,stream_sha256=ahash(ids),saved_references=list(k for k in a if k.startswith('reference_')),available_prior_caches=list(k for k in extra if 'prior' in k),available_reused_variants=[v for v in j['variants'] if v in extra],provenance=provenance))
        if len(rows)%16==0:stage('reuse_audit',audited_core_streams=len(rows),total_core_streams=192)
    atomic(OUT/'reuse_ledger.json',dict(audited_utc=now(),rows=rows,core_streams=len(rows),reusable_core_variant_rows=sum(len(r['available_reused_variants']) for r in rows)))

def run_phase(phase,identity):
    todo=[]
    for j in matrix():
        if j['phase']!=phase:continue
        p=OUT/'conditions'/key(j)/'summary.json'
        if p.exists():verify(p,identity)
        else:todo.append(j)
    if not todo:return
    ps=[]
    try:
        for w,gpu in enumerate(CFG['execution']['gpus']):
            group=todo[w::2]
            if not group:continue
            jobs=OUT/f'jobs_{phase}_{w}.json';atomic(jobs,group);log=(LOG/f'{phase}_{w}.log').open('a')
            p=subprocess.Popen([sys.executable,'-u','-m','cifar_focused_v1.runner','--jobs',str(jobs),'--worker',str(w)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
            ps.append((p,log));atomic(OUT/f'worker_process_{w}.json',dict(pid=p.pid,physical_gpu=gpu,phase=phase,jobs=len(group),started_utc=now()))
        while any(p.poll() is None for p,_ in ps):
            stop_check()
            if any(p.poll() not in (None,0) for p,_ in ps):raise RuntimeError('Focused accuracy worker failed; inspect worker log')
            selected=[j for j in matrix() if j['phase']==phase];done=[j for j in selected if (OUT/'conditions'/key(j)/'summary.json').exists()]
            stage('accuracy',phase=phase,complete_bundles=len(done),total_bundles=len(selected),complete_variant_rows=sum(len(j['variants']) for j in done));time.sleep(15)
        assert all(p.returncode==0 for p,_ in ps)
    finally:
        for p,log in ps:
            if p.poll() is None:p.terminate();p.wait(timeout=30)
            log.close()
    command('cifar_focused_v1.report')

def main():
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);stop_check()
    for proc in Path('/proc').glob('[0-9]*'):
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except (OSError,ProcessLookupError):continue
        if b'cifar_focused_v1.runner' in args or b'cifar_focused_v1.timing' in args:raise RuntimeError(f'Surviving focused worker {proc.name}; do not duplicate')
    atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now()))
    try:
        if not (OUT/'FROZEN.json').exists():
            stage('reuse_audit');audit_reuse()
            for gpu in CFG['execution']['gpus']:
                stage('preflight',physical_gpu=gpu);command('cifar_focused_v1.preflight',gpu=gpu)
        identity=freeze();atomic(OUT/'matrix.json',matrix())
        for phase in ('core','alpha','batch','correlation'):run_phase(phase,identity)
        stage('isolated_timing')
        for ds in CFG['datasets']:
            for method in CFG['timing']['methods']:
                stop_check();stage('isolated_timing',dataset=ds,method=method)
                command('cifar_focused_v1.timing','--dataset',ds,'--method',method,gpu=0)
        command('cifar_focused_v1.report','--require-complete')
        atomic(OUT/'COMPLETE.json',dict(complete=True,completed_utc=now(),fingerprint=identity,accuracy_bundles=256,maximum_accuracy_rows=1152,report_sha256=sha(OUT/'aggregate.json')))
        stage('complete',accuracy_bundles=256,timing_rows=20)
    except Exception as e:
        atomic(OUT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));stage('failed',error=repr(e));raise

if __name__=='__main__':main()
