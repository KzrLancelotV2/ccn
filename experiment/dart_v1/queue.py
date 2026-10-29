"""Finite, resumable, locked server campaign; never starts a local GPU process."""
import fcntl
import os
import subprocess
import sys
import time
import traceback
from .common import *
from .prepare import prepare
from .runner import reset_job


def idle():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [int(a[0]) for l in text.splitlines() if len(a:=l.split(','))==3 and int(a[0]) in [0,1,3] and int(a[1])<256 and int(a[2])==0]


def gpu_lock(g):
    p=ROOT/'results/note_paper_v1'/f'gpu_{g}.lock';f=p.open('a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:f.close();return None
    return f


def progress(stage,done,active,**kw):
    js=jobs()
    atomic(OUT/'progress.json',dict(stage=stage,completed=len(done),expected=len(js),
        by_method={m:sum(j['method']==m and key(j) in done for j in js) for m in METHODS},
        by_profile={n:sum(j['profile']==n and key(j) in done for j in js) for n in PROFILES},
        active={str(g):dict(pid=v[0].pid,method=v[3][0]['method'],profile=v[3][0]['profile'],phase=v[3][0]['phase'],jobs=len(v[3])) for g,v in active.items()},updated_utc=now(),**kw))


def launch(module,args,gpu,label):
    log=(LOG/(label+'.log')).open('a')
    p=subprocess.Popen([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
    return p,log


def main():
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for p in Path('/proc').glob('[0-9]*'):
        try:args=(p/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        if any(x in args for x in [b'dart_v1.runner',b'dart_v1.validation',b'dart_v1.timing',b'dart_v1.train']):raise RuntimeError('Surviving campaign worker '+p.name)
    atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now()))
    done=set();active={};aux=None;auxlock=None
    try:
        progress('preparing_frozen_matrix',done,active);fp=prepare()
        dependency=ROOT/'results/unitta_v1/COMPLETE.json'
        while not dependency.exists():
            hold()
            failure=ROOT/'results/unitta_v1/FAILURE.json'
            progress('waiting_for_UniTTA',done,active,dependency=str(dependency),dependency_failure_present=failure.exists())
            time.sleep(30)
        cm=json.loads(dependency.read_text());assert cm['complete']
        assert cm['fingerprint']==CFG['dependency_fingerprint']
        for n,h in cm['files'].items(): assert sha(dependency.parent/n)==h
        assert not (dependency.parent/'USER_HOLD.json').exists()

        if (OUT/'COMPLETE.json').exists():
            cm=json.loads((OUT/'COMPLETE.json').read_text());assert cm['fingerprint']==fp
            for n,h in cm['files'].items():assert sha(OUT/n)==h
            return
        for name in PROFILES:
            from .train import prepared
            if prepared(name,fp): continue
            while True:
                hold();found=next(((g,gl) for g in idle() if (gl:=gpu_lock(g)) is not None),None)
                if found:break
                progress('waiting_for_source_training_gpu',done,active,profile=name);time.sleep(10)
            gpu,auxlock=found
            p,log=launch('dart_v1.train',['--profile',name],gpu,f'train_{name}');aux=(p,log)
            while p.poll() is None:
                hold();progress('source_refiner_training',done,active,profile=name,pid=p.pid);time.sleep(10)
            log.close();aux=None;auxlock.close();auxlock=None
            assert p.returncode==0 and prepared(name,fp),'Source refiner training failed'
        for name in PROFILES:
            for method in METHODS:
                gate=OUT/'validation'/f'{method}__{name}.json'
                if gate.exists():
                    m=json.loads(gate.read_text());assert m['passed'] and m['fingerprint']==fp;continue
                while True:
                    hold();found=next(((g,gl) for g in idle() if (gl:=gpu_lock(g)) is not None),None)
                    if found:break
                    progress('waiting_for_validation_gpu',done,active,profile=name,method=method);time.sleep(10)
                gpu,auxlock=found
                p,log=launch('dart_v1.validation',['--method',method,'--profile',name],gpu,f'validation_{method}_{name}');aux=(p,log)
                while p.poll() is None:
                    hold();progress('source_only_validation',done,active,profile=name,method=method,pid=p.pid);time.sleep(3)
                log.close();aux=None;auxlock.close();auxlock=None
                assert p.returncode==0,f'Source-only gate failed: {method}/{name}; inspect validation log'
        progress('auditing_completed_outputs',done,active)
        js=jobs()
        for j in js:
            if (directory(j)/'summary.json').exists():verify(j,fp);done.add(key(j))
        counter=0
        while len(done)<len(js) or active:
            hold()
            for gpu,(p,log,gl,subset) in list(active.items()):
                if p.poll() is not None:
                    for j in subset:
                        if (directory(j)/'summary.json').exists():verify(j,fp);done.add(key(j))
                    log.close();gl.close();del active[gpu]
                    assert p.returncode==0,f'Accuracy worker failed on GPU{gpu}; completed outputs retained, inspect worker log and condition FAILURE.json'
            busy={key(j) for v in active.values() for j in v[3]}
            for gpu in idle():
                if gpu in active:continue
                available=[j for j in js if key(j) not in done and key(j) not in busy and
                           (j['phase']!='transition' or all(key(reset_job(j,c)) in done for c in segment_names(j)))]
                if not available:continue
                gl=gpu_lock(gpu)
                if gl is None:continue
                first=available[0]
                subset=[j for j in available if j['method']==first['method'] and j['profile']==first['profile'] and j['phase']==first['phase']][:36]
                counter+=1;label=f'gpu{gpu}_{os.getpid()}_{counter}_{first["method"]}_{first["profile"]}'
                jp=OUT/'dispatch'/(label+'.json');atomic(jp,subset)
                p,log=launch('dart_v1.runner',['--jobs',str(jp)],gpu,label);active[gpu]=(p,log,gl,subset);busy.update(key(j) for j in subset)
            progress('evaluating' if active else 'waiting_for_idle_gpu',done,active);time.sleep(8)
        atomic(OUT/'ACCURACY_COMPLETE.json',dict(complete=True,jobs=2200,fingerprint=fp,completed_utc=now()))
        for name in PROFILES[:2]:
            for method in METHODS:
                while True:
                    hold();gl=gpu_lock(0) if 0 in idle() else None
                    if gl:break
                    progress('waiting_for_isolated_timing',done,active);time.sleep(10)
                auxlock=gl
                p,log=launch('dart_v1.timing',['--method',method,'--profile',name],0,f'timing_{method}_{name}');aux=(p,log)
                while p.poll() is None:hold();progress('isolated_timing',done,active,method=method,profile=name);time.sleep(5)
                log.close();aux=None;auxlock.close();auxlock=None;assert p.returncode==0,'Timing failed'
        p,log=launch('dart_v1.report',['--require-complete'],-1,'final_report');aux=(p,log)
        while p.poll() is None:hold();progress('final_raw_audit',done,active);time.sleep(10)
        log.close();aux=None;assert p.returncode==0,'Final audit/report failed'
        a=json.loads((OUT/'aggregate.json').read_text());assert a['complete'] and a['full_raw_audit']
        files=['REPORT.md','aggregate.json','per_condition.csv','per_transition_segment.csv','FROZEN.json','matrix.json','reference_index.json']
        atomic(OUT/'COMPLETE.json',dict(complete=True,jobs=2200,fingerprint=fp,files={n:sha(OUT/n) for n in files},completed_utc=now()))
        progress('complete',done,active)
    except Exception as e:
        atomic(OUT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()))
        progress('failed',done,active,error=repr(e));raise
    finally:
        if aux:
            p,log=aux
            if p.poll() is None:p.terminate();p.wait(timeout=30)
            log.close()
        if auxlock:auxlock.close()
        for p,log,gl,subset in active.values():
            if p.poll() is None:p.terminate();p.wait(timeout=30)
            log.close();gl.close()


if __name__=='__main__':main()
