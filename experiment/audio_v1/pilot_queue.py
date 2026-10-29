"""Small reusable first pass. Never automatically resumes the full queue."""
import os,sys,subprocess,time,json,traceback,fcntl
from audio_v1.common import *

def report():
    from audio_v1.benchmark import metrics,result_key
    scope=json.loads((HERE/'pilot_scope.json').read_text());rows=[];coverage={}
    for ds,fold in scope['jobs']:
        name=job_name(ds,fold);n=0
        for c,l in scope['conditions']:
            for regime in scope['regimes']:
                for seed in scope['stream_seeds']:
                    for method in CFG['methods']:
                        folder=OUT/name/result_key(c,l,regime,seed,method);p=folder/'summary.json'
                        if not p.exists():continue
                        r=json.loads(p.read_text());assert r['complete'];assert digest(folder/'predictions.npz')==r['raw_sha256']
                        with np.load(folder/'predictions.npz') as raw:
                            assert metrics(raw['labels'],raw['logits'].argmax(1),classes(ds))==r['scores']['native']
                        rows.append(r);n+=1
        coverage[name]={'completed':n,'expected':88}
    agg=[]
    for ds,fold in scope['jobs']:
        for regime in scope['regimes']:
            for method in CFG['methods']:
                rr=[r for r in rows if r['dataset']==ds and r['fold']==fold and r['regime']==regime and r['method']==method and r['corruption']!='clean']
                if len(rr)!=3:continue
                for readout in rr[0]['scores']:
                    agg.append({'dataset':ds,'fold':fold,'regime':regime,'method':method,'readout':readout,'accuracy':float(np.mean([r['scores'][readout]['accuracy'] for r in rr])),'macro_f1':float(np.mean([r['scores'][readout]['macro_f1'] for r in rr]))})
    out=OUT/'pilot_v1';out.mkdir(exist_ok=True)
    atomic_json(out/'aggregate.json',{'scope':scope,'coverage':coverage,'rows':agg,'clean_rows':[r for r in rows if r['corruption']=='clean'],'complete':all(v['completed']==v['expected'] for v in coverage.values())})
    text=['# Audio first-pass pilot','','Development results: one seed, one Urban fold, three corruption types at level2. Not a full benchmark. Main CCN has no output EM.','',str(coverage),'','| Dataset | Order | Method | Accuracy | Macro-F1 |','|---|---|---|---:|---:|']
    for r in agg:
        if r['readout']=='native':text.append(f"| {r['dataset']} | {r['regime']} | {r['method']} | {100*r['accuracy']:.2f}% | {100*r['macro_f1']:.2f}% |")
    text+=['','Extensions, same-prior attribution and clean outcomes are preserved in aggregate.json and raw files. Full-study conditions are reused, not rerun.']
    (out/'REPORT.md').write_text('\n'.join(text)+'\n')

def run():
    lock=(MAN/'pilot_queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    assert (MAN/'FULL_SWEEP_HOLD.json').exists()
    scope=json.loads((HERE/'pilot_scope.json').read_text())
    status={'pid':os.getpid(),'status':'running','completed':[],'scope_sha256':digest(HERE/'pilot_scope.json'),'full_sweep':'held until user resumes'}
    def save(**kwargs):status.update(kwargs,updated=time.time());atomic_json(MAN/'pilot_queue.json',status)
    try:
        # The already-running speech source fit finishes without losing progress.
        existing=MAN/'speech_training.json'
        if existing.exists():
            pid=json.loads(existing.read_text()).get('pid')
            if pid:
                save(stage='waiting_for_existing_speech_source',source_pid=pid)
                while Path(f'/proc/{pid}/stat').exists():
                    stat=Path(f'/proc/{pid}/stat').read_text().split()
                    if stat[2]=='Z':break
                    cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
                    if 'audio_v1.source' not in cmd:break
                    time.sleep(5)
        for ds,fold in scope['jobs']:
            name=job_name(ds,fold)
            for stage in ['source','prepare','validate','pilot_benchmark']:
                save(stage=stage,job=name)
                args=[sys.executable,'-u','-m','audio_v1.'+stage,'--dataset',ds,'--fold',str(fold)]
                if stage=='validate':args.append('--pilot')
                with (ROOT/'logs/audio_v1'/f'{name}_pilot_{stage}.log').open('a') as log:
                    subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                status['completed'].append([name,stage]);save()
            report()
        save(status='complete',stage='complete');report()
    except Exception:
        save(status='failed',error=traceback.format_exc());raise

if __name__=='__main__':run()
