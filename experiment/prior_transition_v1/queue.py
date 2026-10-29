"""Finite queue after existing paper work; exclusive shared A100 ownership."""
import fcntl,subprocess,time,traceback
from .common import *

def freeze():
    path=OUT/'FROZEN.json'
    if path.exists():return identity()
    pre=OUT/'CPU_PREFLIGHT.json';m=json.loads(pre.read_text());assert m['passed'] and m['protocol_sha256']==sha(PKG/'protocol.json')
    old=ROOT/'results/paper_completion_v1/FROZEN.json';f=json.loads(old.read_text())
    files=dict(f['files']);files[str(old.relative_to(ROOT))]=sha(old)
    for p in list(PKG.glob('*.py'))+[PKG/'protocol.json',pre]+list((OUT/'streams').glob('*.npz')):files[str(p.relative_to(ROOT))]=sha(p)
    for rel,h in files.items():assert sha(ROOT/rel)==h,rel
    atomic(path,dict(protocol=CFG,files=files,before_target_evaluation=True,created_utc=now()));return identity()

def idle():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
    return [v[0] for line in s.splitlines() if (v:=[int(x.strip()) for x in line.split(',')])[0] in CFG['execution']['gpus'] and v[1]==0 and v[2]<256]

def main():
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for p in Path('/proc').glob('[0-9]*'):
        try:a=(p/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        assert b'prior_transition_v1.runner' not in a,'Surviving prior-transition worker '+p.name
    active={};done=set();atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now()))
    def status(stage,**kw):atomic(OUT/'progress.json',dict(stage=stage,completed=len(done),expected=len(jobs()),active={str(g):dict(pid=v[0].pid,jobs=len(v[3])) for g,v in active.items()},updated_utc=now(),**kw))
    try:
        fp=freeze();atomic(OUT/'matrix.json',jobs())
        if (OUT/'COMPLETE.json').exists():
            c=json.loads((OUT/'COMPLETE.json').read_text());assert c['fingerprint']==fp and c['aggregate_sha256']==sha(OUT/'aggregate.json');return
        dep=ROOT/'results/paper_completion_v1'
        while not (dep/'COMPLETE.json').exists():
            hold();status('queued_after_paper_completion_and_NOTE_timing',dependency_failure=(dep/'FAILURE.json').exists());time.sleep(30)
        m=json.loads((dep/'COMPLETE.json').read_text());assert m['complete'] and m['aggregate_sha256']==sha(dep/'aggregate.json')
        from paper_completion_v1.common import identity as parent_identity
        assert m['fingerprint']==parent_identity()
        # Parent completion audits all NOTE assets; pin its model identities as well.
        note_dep=dep/'NOTE_DEPENDENCY.json';provenance=dict(parent_complete_sha256=sha(dep/'COMPLETE.json'),note_dependency_sha256=sha(note_dep))
        if (OUT/'DEPENDENCY.json').exists():assert json.loads((OUT/'DEPENDENCY.json').read_text())==provenance
        else:atomic(OUT/'DEPENDENCY.json',provenance)
        for j in jobs():
            if (directory(j)/'summary.json').exists():verify(j,fp);done.add(key(j))
        counter=0
        while len(done)<len(jobs()) or active:
            hold()
            for gpu,(p,log,gl,subset) in list(active.items()):
                if p.poll() is not None:
                    assert p.returncode==0,f'Worker failure on GPU{gpu}'
                    for j in subset:verify(j,fp);done.add(key(j))
                    log.close();gl.close();del active[gpu]
            busy={key(j) for v in active.values() for j in v[3]}
            for gpu in idle():
                if gpu in active:continue
                available=[j for j in jobs() if key(j) not in done and key(j) not in busy]
                if not available:continue
                gl=(ROOT/f'results/note_paper_v1/gpu_{gpu}.lock').open('a')
                try:fcntl.flock(gl,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:gl.close();continue
                first=available[0];subset=[j for j in available if j['dataset']==first['dataset'] and j['group']==first['group']][:3]
                counter+=1;label=f'gpu{gpu}_{os.getpid()}_{counter}';path=OUT/'dispatch'/(label+'.json');atomic(path,subset)
                log=(LOG/(label+'.log')).open('a');p=subprocess.Popen([sys.executable,'-u','-m','prior_transition_v1.runner','--jobs',str(path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
                active[gpu]=(p,log,gl,subset);busy.update(key(j) for j in subset)
            status('running');time.sleep(15)
        from .report import report
        status('final_raw_audit');m=report(True);assert m['complete']
        from .render import render
        render(m)
        atomic(OUT/'COMPLETE.json',dict(complete=True,jobs=48,fingerprint=fp,aggregate_sha256=sha(OUT/'aggregate.json'),report_sha256=sha(OUT/'REPORT.md'),csv_sha256=sha(OUT/'per_phase.csv'),completed_utc=now()));status('complete')
    except Exception as e:atomic(OUT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));raise
    finally:
        for p,log,gl,subset in active.values():
            if p.poll() is None:p.terminate();p.wait(timeout=30)
            log.close();gl.close()

if __name__=='__main__':main()
