"""Finite, locked Tiny-only queue. Stops on failed checks, never changes settings."""
import sys,os,json,subprocess,time,fcntl,traceback,hashlib
from .common import *
from .benchmark import jobs,key,path_for,verify

LOG=ROOT/'logs/tiny_v1'
def execution():
    path=OUT/'execution_override.json'
    row=json.loads(path.read_text()) if path.exists() else dict(gpus=[CFG['execution']['gpu']],workers_per_gpu=CFG['execution']['workers'])
    assert row['gpus'] and len(set(row['gpus']))==len(row['gpus'])
    assert all(type(g) is int and g>=0 for g in row['gpus'])
    assert type(row['workers_per_gpu']) is int and row['workers_per_gpu']>0
    return row

def worker_layout():
    e=execution()
    return [gpu for gpu in e['gpus'] for _ in range(e['workers_per_gpu'])]

def command(module,*args,gpu=None):
    gpu=execution()['gpus'][0] if gpu is None else gpu
    stage('running_stage',module=module,args=list(args),physical_gpu=gpu)
    with (LOG/(module.rsplit('.',1)[-1]+'_'+('_'.join(args) or 'main')+f'_gpu{gpu}.log')).open('a') as log:
        subprocess.run([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)})

def record_validation(gpu):
    row=dict(physical_gpu=gpu,checked_utc=now(),checks={})
    for name in ('foundation_validation','adapter_validation'):
        check=json.loads((OUT/(name+'.json')).read_text());assert check['passed']
        row['checks'][name]=check
    atomic(OUT/f'validation_gpu_{gpu}.json',row)

def freeze():
    if (OUT/'FROZEN.json').exists():return frozen()
    for name in ('foundation_validation','adapter_validation'):
        r=json.loads((OUT/(name+'.json')).read_text());assert r['passed'] and r['protocol_sha256']==protocol_sha()
    row=dict(frozen_utc=now(),protocol_sha256=protocol_sha(),code=code_hashes(),
             source_artifacts={p.name:sha(p) for p in sorted(CAL.iterdir()) if p.is_file() and '.pending' not in p.name},
             inventory_sha256=sha(OUT/'inventory.json'),cache_manifest_sha256=sha(OUT/'cache_manifest.json'),
             target_results_seen_before_freeze=False,temperature=source_load('temperature')['temperature'],
             ttn_recipe_frozen=True,ttn_fit_schedule='After first nine methods; source-only, no selection from target results',
             hardware=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
             execution_layout=execution(),validation_by_gpu={str(g):json.loads((OUT/f'validation_gpu_{g}.json').read_text()) for g in execution()['gpus']})
    assert not list((OUT/'conditions').glob('*/summary.json'))
    atomic(OUT/'FROZEN.json',row);return row

def dispatch(method):
    frozen();identity=sha(OUT/'FROZEN.json');pending=[];reused=0
    for j in jobs(method):
        if path_for(j).exists():verify(j,identity);reused+=1
        else:pending.append(j)
    stage('benchmark_method',method=method,complete=reused,remaining=len(pending),total=684)
    if not pending:return
    processes=[]
    try:
        layout=worker_layout()
        for w,gpu in enumerate(layout):
            group=pending[w::len(layout)]
            if not group:continue
            path=OUT/f'jobs_{method}_{w}.json';atomic(path,group)
            log=(LOG/f'{method}_{w}.log').open('a')
            proc=subprocess.Popen([sys.executable,'-u','-m','tiny_v1.benchmark','--jobs',str(path),'--worker',str(w)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)})
            processes.append((proc,log));atomic(OUT/f'worker_process_{w}.json',dict(pid=proc.pid,method=method,physical_gpu=gpu,assigned_conditions=len(group),started_utc=now()))
        while any(proc.poll() is None for proc,log in processes):
            if any(proc.poll() not in (None,0) for proc,log in processes):raise RuntimeError(f'{method} worker failed; see logs/tiny_v1')
            complete=sum(path_for(j).exists() for j in jobs(method));stage('benchmark_method',method=method,complete=complete,total=684,physical_gpus=execution()['gpus'],workers=len(layout));time.sleep(30)
        assert all(proc.returncode==0 for proc,log in processes)
    finally:
        for proc,log in processes:
            if proc.poll() is None:proc.terminate();proc.wait(timeout=30)
            log.close()
    assert all(path_for(j).exists() for j in jobs(method))
    command('tiny_v1.report')

def main():
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # A restarted queue must never race a worker left alive by a killed owner.
    for proc in Path('/proc').glob('[0-9]*'):
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if b'tiny_v1.benchmark' in args or b'tiny_v1.train_ttn' in args:raise RuntimeError(f'Existing Tiny worker PID {proc.name}; preserve it, do not duplicate')
    os.environ['CUDA_VISIBLE_DEVICES']=str(execution()['gpus'][0]);setup()
    atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now(),protocol_sha256=protocol_sha(),execution_layout=execution()))
    try:
        command('tiny_v1.prepare','data')
        if not (OUT/'FROZEN.json').exists():
            command('tiny_v1.validate','foundation');command('tiny_v1.prepare','source');command('tiny_v1.validate','adapters')
            record_validation(execution()['gpus'][0])
            for gpu in execution()['gpus'][1:]:
                command('tiny_v1.validate','foundation',gpu=gpu);command('tiny_v1.validate','adapters',gpu=gpu);record_validation(gpu)
        freeze()
        command('tiny_v1.validate','released_validation')
        for method in CFG['methods']:
            if method=='ttn':
                command('tiny_v1.train_ttn')
                for gpu in execution()['gpus']:
                    command('tiny_v1.validate','ttn',gpu=gpu)
                    atomic(OUT/f'ttn_validation_gpu_{gpu}.json',dict(physical_gpu=gpu,check=json.loads((OUT/'ttn_validation.json').read_text())))
            dispatch(method)
        command('tiny_v1.report','--require-complete')
        atomic(OUT/'COMPLETE.json',dict(complete=True,completed_utc=now(),conditions=6840,fingerprint=sha(OUT/'FROZEN.json'),report_sha256=sha(OUT/'aggregate.json')))
        stage('complete',conditions=6840)
    except Exception as e:
        atomic(OUT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()))
        stage('failed',error=repr(e));raise

if __name__=='__main__':main()
