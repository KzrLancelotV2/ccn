"""Operational continuation only; leaves frozen Tiny scientific files unchanged."""
import os, sys, json, time, signal, subprocess, fcntl, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tiny_v1.common import OUT, CAL, CFG, atomic, now, sha, frozen
from tiny_v1.benchmark import jobs, path_for, verify

LOG = ROOT/'logs/tiny_v1'
STATE = OUT/'overnight_resume'

def proc(pid):
    p = Path('/proc')/str(pid)
    if not p.exists(): return None
    fields = (p/'stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=pid, state=fields[0], start_ticks=int(fields[19]),
                args=(p/'cmdline').read_bytes().split(b'\0')[:-1])

def checked(row):
    p = proc(row['pid'])
    assert p and p['start_ticks'] == row['start_ticks'], ('identity', row, p)
    assert p['args'] == [s.encode() for s in row['args']], ('args', row, p)
    return p

def status(stage, **kw):
    atomic(STATE/'progress.json', dict(stage=stage, updated_utc=now(), **kw))

def command(module, *args, gpu):
    with (LOG/f'overnight_{module.split(".")[-1]}_{"_".join(args)}_gpu{gpu}.log').open('a') as log:
        subprocess.run([sys.executable, '-u', '-m', module, *args], cwd=ROOT,
                       env={**os.environ, 'CUDA_VISIBLE_DEVICES':str(gpu)},
                       stdout=log, stderr=subprocess.STDOUT, check=True)

def prepare3():
    frozen()
    command('tiny_v1.validate', 'foundation', gpu=3)
    command('tiny_v1.validate', 'adapters', gpu=3)
    atomic(STATE/'validation_gpu_3.json', {n:json.loads((OUT/f'{n}.json').read_text())
           for n in ['foundation_validation','adapter_validation']})
    command('tiny_v1.train_ttn', gpu=3)
    command('tiny_v1.validate', 'ttn', gpu=3)
    atomic(STATE/'gpu3_ready.json', dict(ready=True, completed_utc=now(),
           ttn_sha256=sha(CAL/'ttn.pt'), validation=json.loads((OUT/'ttn_validation.json').read_text())))

def corrupt_jobs(method=None):
    return [j for j in jobs(method) if j['corruption'] != 'clean']

def dispatch(method, gpus):
    frozen(); fingerprint=sha(OUT/'FROZEN.json'); pending=[]; reused=0
    for j in corrupt_jobs(method):
        if path_for(j).exists(): verify(j, fingerprint); reused+=1
        else: pending.append(j)
    status('benchmark', method=method, reused=reused, pending=len(pending), gpus=gpus)
    handles=[]
    try:
        layout=[g for g in gpus for _ in range(2)]
        for w,gpu in enumerate(layout):
            group=pending[w::len(layout)]
            if not group: continue
            wid=f'overnight_{w}'
            jp=STATE/f'jobs_{method}_{w}.json'; atomic(jp, group)
            log=(LOG/f'overnight_{method}_{w}.log').open('a')
            p=subprocess.Popen([sys.executable,'-u','-m','tiny_v1.benchmark','--jobs',str(jp),'--worker',wid],
                cwd=ROOT, env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)}, stdout=log, stderr=subprocess.STDOUT)
            handles.append((p,log))
            atomic(STATE/f'worker_{w}.json',dict(pid=p.pid,method=method,gpu=gpu,assigned=len(group),started_utc=now()))
        while any(p.poll() is None for p,_ in handles):
            assert all(p.poll() in (None,0) for p,_ in handles), f'{method} worker failed'
            status('benchmark',method=method,complete=sum(path_for(j).exists() for j in corrupt_jobs(method)),total=675,gpus=gpus)
            time.sleep(30)
        assert all(p.returncode==0 for p,_ in handles)
    finally:
        for p,log in handles:
            if p.poll() is None: p.terminate(); p.wait(timeout=60)
            log.close()
    for j in corrupt_jobs(method): verify(j,fingerprint)

def report():
    # Restrict reporting to valid corruption scope, without editing frozen code.
    import tiny_v1.report as r
    r.jobs=corrupt_jobs
    for name in ['REPORT.md','aggregate.json']:
        p=OUT/name
        if p.exists(): (STATE/('prior_'+name)).write_bytes(p.read_bytes())
    sys.argv=['corruption-report','--require-complete']; r.main()
    a=json.loads((OUT/'aggregate.json').read_text())
    a.update(expected=6750, complete=True, full_study_complete=False,
             completion_scope='corruptions_only', clean_reference_quarantined=True,
             operational_resume=json.loads((STATE/'authorization.json').read_text()))
    atomic(OUT/'CORRUPTION_aggregate.json',a)
    lines=(OUT/'REPORT.md').read_text().splitlines(); clean=False; result=[]
    for line in lines:
        if line.startswith('## Clean test accuracy'): clean=True; continue
        if clean and line.startswith('## '): clean=False
        if clean: continue
        line=line.replace('/6840','/6750')
        line=line.replace('All 10000 Tiny-C identities are paired to original clean test images (not the validation set).',
            'Clean-reference identity pairing is unresolved; all clean results are quarantined and excluded.')
        result.append(line)
    result.insert(2,'Scope: corruption-only completion; clean-reference evaluation remains on validity hold.')
    (OUT/'CORRUPTION_REPORT.md').write_text('\n'.join(result)+'\n')
    # Generic report must not accidentally expose quarantined clean results.
    atomic(OUT/'aggregate.json',a)
    (OUT/'REPORT.md').write_text('\n'.join(result)+'\n')
    atomic(OUT/'CORRUPTION_COMPLETE.json',dict(complete=True,scope='corruptions_only',conditions=6750,
        completed_utc=now(),fingerprint=sha(OUT/'FROZEN.json'),aggregate_sha256=sha(OUT/'CORRUPTION_aggregate.json')))

def main():
    STATE.mkdir(exist_ok=True); LOG.mkdir(exist_ok=True)
    guard=(STATE/'resume.lock').open('a'); fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen(); hold=json.loads((OUT/'TINY_USER_HOLD.json').read_text())
    assert hold['status']=='paused_by_user'
    for row in hold['processes']: assert checked(row)['state']=='T'
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
    stats={int(x.split(',')[0]):[int(v.strip()) for v in x.split(',')[1:]] for x in gpu.splitlines()}
    assert all(stats[g][0]==0 for g in [0,1,3]) and stats[3][1]==0, stats
    atomic(STATE/'original_hold.json',hold)
    atomic(STATE/'authorization.json',dict(user_request='Resume Tiny ImageNet jobs overnight using all currently free GPUs',
        client_date='2026-10-26',recorded_utc=now(),gpus=[0,1,3],workers_per_gpu=2,
        unchanged_scientific_fingerprint=sha(OUT/'FROZEN.json'),clean_reference_excluded=True,
        scheduling_only=True,initial_gpu_snapshot=gpu,script_sha256=sha(Path(__file__))))
    # Replace only the suspended scheduling parent; its in-flight workers survive.
    os.kill(hold['queue']['pid'],signal.SIGKILL)
    for _ in range(50):
        p=proc(hold['queue']['pid'])
        if p is None or p['state']=='Z': break
        time.sleep(.1)
    lock=(OUT/'queue.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(STATE/'queue_owner.json',dict(pid=os.getpid(),started_utc=now(),gpus=[0,1,3]))
    # Resume dataloaders before their benchmark parents, preserving current streams.
    for row in reversed(hold['processes']):
        if row['pid']==hold['queue']['pid']: continue
        checked(row); os.kill(row['pid'],signal.SIGCONT)
    hold.update(status='resumed_by_user',resumed_utc=now(),resume_record=str(STATE/'authorization.json'))
    atomic(OUT/'TINY_USER_HOLD.json',hold)
    prep_log=(LOG/'overnight_gpu3_preparation.log').open('a')
    prep=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--prepare3'],cwd=ROOT,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'3'},stdout=prep_log,stderr=subprocess.STDOUT)
    atomic(STATE/'gpu3_preparation_process.json',dict(pid=prep.pid,gpu=3,started_utc=now()))
    original_workers=[r for r in hold['processes'] if r['ppid']==hold['queue']['pid']]
    while True:
        assert prep.poll() in (None,0), 'GPU3 preparation failed; inspect log'
        live=False
        for row in original_workers:
            p=proc(row['pid'])
            if p and p['start_ticks']==row['start_ticks'] and p['state']!='Z': live=True
            else:
                wid=row['args'][-1]; state=json.loads((OUT/f'worker_{wid}.json').read_text())
                assert state['pid']==row['pid'] and state['state']=='complete', ('original worker failure',state)
        status('finishing_preserved_ccn',complete=sum(path_for(j).exists() for j in corrupt_jobs('ccn')),
               total=675,gpus=[0,1],gpu3='TTN source preparation and validation')
        if not live: break
        time.sleep(30)
    dispatch('ccn',[0,1])
    for method in CFG['methods']:
        if method in ['ccn','ttn']: continue
        assert prep.poll() in (None,0), 'GPU3 preparation failed'
        dispatch(method,[0,1,3] if prep.poll()==0 else [0,1])
    while prep.poll() is None:
        status('waiting_for_ttn_source_preparation',gpu=3);time.sleep(30)
    assert prep.returncode==0
    prep_log.close()
    for gpu in [0,1]: command('tiny_v1.validate','ttn',gpu=gpu)
    dispatch('ttn',[0,1,3]);report();status('corruption_complete',conditions=6750,clean_reference_held=True)

if __name__=='__main__':
    try:
        if '--prepare3' in sys.argv: prepare3()
        else: main()
    except Exception as e:
        STATE.mkdir(exist_ok=True)
        atomic(STATE/('PREPARATION_FAILURE.json' if '--prepare3' in sys.argv else 'FAILURE.json'),
               dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()))
        raise
