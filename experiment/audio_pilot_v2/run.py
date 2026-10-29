"""Source-only validation, finite multi-GPU pilot and raw-audited reporting."""
import argparse,copy,fcntl,gc,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from audio_v1.common import ROOT,CKPT,MAN,new_model,prepare_splits,seed_all,atomic_json,digest,Waves
from audio_v1.prepare import cap_rows,mel_data,ordered_ids
from audio_v1.ports import build
from audio_v1.validate import state_of,state_digest
from audio_v1.corruptions import CorruptedWaves,cache_features
from audio_v1.pilot_benchmark import metrics
from src.normalization import MomentPredictor
from src.baselines import BalancedPre,official_modules

PKG=Path(__file__).resolve().parent
CFG=json.loads((PKG/'protocol.json').read_text())
OUT=ROOT/'results/audio_pilot_v2';LOG=ROOT/'logs/audio_pilot_v2'
MODEL=CKPT/'speech/best.pt';CAL=CKPT/'speech/calibration.pt'

def now():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def atomic(p,v):atomic_json(p,v)
def policy():
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    seed_all(1701)

def jobs():
    return [dict(corruption=c,level=l,regime=r,method=m) for c,l in CFG['conditions'] for m in CFG['methods'] for r in CFG['regimes']]
def key(j):return f"{j['corruption']}_L{j['level']}__{j['regime']}__101__{j['method']}"
def folder(j):return OUT/'conditions'/key(j)

def freeze():
    files=list(PKG.glob('*.py'))+[PKG/'protocol.json']
    files+=list((ROOT/'audio_v1').glob('*.py'))+[ROOT/'audio_v1/protocol.json']
    files+=list((ROOT/'src').glob('*.py'))
    for name in ['TRIBE','tent']:
        files+=list((ROOT/'third_party'/name).rglob('*.py'))
    files += [ROOT/'third_party/DHAuDS/lib/corruption.py',ROOT/'third_party/DHAuDS/lib/constants.py',MAN/'speech_split.json',CKPT/'speech/COMPLETE.json',MODEL,CAL,ROOT/'logs/audio_v1/numeric_diagnostic_20261027.log']
    frozen=OUT/'FROZEN.json'
    if frozen.exists():
        obj=json.loads(frozen.read_text())
        for p,h in obj['files'].items():assert digest(ROOT/p)==h,('Changed frozen file',p)
    else:
        obj=dict(created_utc=now(),protocol=CFG,files={str(p.relative_to(ROOT)):digest(p) for p in files},before_target_evaluation=True,source_only_diagnostic='logs/audio_v1/numeric_diagnostic_20261027.log')
        atomic(frozen,obj)
    return digest(frozen)

def validate():
    policy();gpu=os.environ['CUDA_VISIBLE_DEVICES'];fp=freeze()
    cal=torch.load(CAL,map_location='cpu',weights_only=False)
    assert cal['checkpoint_sha256']==digest(MODEL)
    rows=cap_rows(prepare_splits('speech')['roles']['temperature_check'],4)
    model=new_model('speech',checkpoint=MODEL)
    xx,yy=mel_data(rows,'speech',model);x=xx[:64].cuda()
    result=dict(passed=False,physical_gpu=gpu,fingerprint=fp,source_only=True,source_sha256=digest(MODEL),methods={},zero_checks=[])
    mp=MomentPredictor(copy.deepcopy(model),cal['moments'],35,cal['source_prior'].cuda())
    for xb in [x,x[:61],x[:1]]:
        with torch.no_grad():
            source=model(xb);mp.configure('source');wrapper=mp.model(xb)
            mp.configure('ccn',x.new_full((35,),1/35),alpha=0);zero=mp.model(xb)
        error=float((zero-source).abs().max())
        assert torch.equal(wrapper,source),'Source wrapper changed evaluation graph'
        assert torch.allclose(zero,source,atol=2e-4,rtol=2e-4),('Original alpha-zero tolerance',len(xb),error)
        result['zero_checks'].append(dict(batch=len(xb),max_error=error,prediction_mismatches=int((zero.argmax(1)!=source.argmax(1)).sum())))
    del mp;gc.collect();torch.cuda.empty_cache()
    for method in CFG['methods']:
        saved=[];first_state=None
        for replay in range(2):
            seed_all(2701);adapter=build(method,'speech',0,cal)
            before=state_digest(adapter);outputs=[]
            for n,xb in enumerate([x,xx[64:125].cuda()]):
                with torch.no_grad():z=adapter(xb)
                assert z.shape==(len(xb),35) and torch.isfinite(z).all(),method
                if n==0 and method in ['source','balanced_bn','tribe']:
                    with torch.no_grad():ref=model(xb)
                    assert torch.allclose(z,ref,atol=2e-4,rtol=2e-4),(method,'Pre-update readout')
                for v in state_of(adapter).values():
                    if v.is_floating_point():assert torch.isfinite(v).all(),(method,'Nonfinite state')
                outputs.append(z.detach().cpu())
            after=state_digest(adapter)
            if replay==0:first_state=after;saved=outputs
            else:
                assert after==first_state,(method,'Reset state mismatch')
                assert all(torch.equal(a,b) for a,b in zip(saved,outputs)),(method,'Reset predictions mismatch')
            if method=='source':assert before==after
            del adapter,z;gc.collect();torch.cuda.empty_cache()
        result['methods'][method]=dict(finite=True,reset_predictions_exact=True,reset_state_exact=True,state_changed=before!=after)
        print('VALIDATED',gpu,method,flush=True)
    _,_,layers,_,_=official_modules()
    ccn=build('ccn','speech',0,cal);balanced=BalancedPre(copy.deepcopy(model),35,.05,.1,layers)
    for xb in [x,xx[64:125].cuda()]:
        with torch.no_grad():ccn(xb);ref=balanced(xb)
        assert torch.equal(ccn.last['warmup'],ref),'Two-batch author BalancedBN warmup parity'
    result['warmup_parity_exact']=True
    del ccn,balanced;gc.collect();torch.cuda.empty_cache()
    clean=CorruptedWaves(rows[:1],'speech','clean',1)[0][0];plain=Waves(rows[:1],'speech')[0][0]
    assert torch.equal(clean,plain)
    with torch.no_grad():assert torch.equal(model(plain[None].cuda()),model(model.frontend(plain[None].cuda())))
    result['frontend_parity_exact']=True;result['corruptions']={}
    for c,l in CFG['conditions']:
        data=CorruptedWaves(rows[:1],'speech',c,l);a,_=data[0];b,_=data[0]
        assert torch.equal(a,b) and len(a)==32000 and torch.isfinite(a).all()
        if c!='clean':assert not torch.equal(a,plain)
        result['corruptions'][c]=dict(deterministic=True,finite=True)
    result.update(passed=True,completed_utc=now());atomic(OUT/f'VALIDATED_gpu{gpu}.json',result)

def prepare():
    policy();fp=freeze();assert json.loads((OUT/f"VALIDATED_gpu{os.environ['CUDA_VISIBLE_DEVICES']}.json").read_text())['passed']
    entries=[]
    for c,l in CFG['conditions']:
        path,y,info=cache_features('speech',0,c,l)
        assert len(y)==11005 and info['split_sha256']==digest(MAN/'speech_split.json')
        entries.append(dict(corruption=c,level=l,path=str(path),sha256=info['sha256'],n=len(y)))
        atomic(OUT/'cache_progress.json',dict(completed=len(entries),expected=4,last=c,updated_utc=now()))
        print('CACHE_READY',c,info['n'],flush=True)
    atomic(OUT/'FEATURES_READY.json',dict(fingerprint=fp,entries=entries,complete=True))

def audit(j,fp):
    d=folder(j);s=json.loads((d/'summary.json').read_text())
    assert s['complete'] and s['fingerprint']==fp and s['job']==j and s['raw_sha256']==digest(d/'predictions.npz')
    sp=prepare_splits('speech');y=np.asarray([r['label'] for r in sp['roles']['test']]);ids=ordered_ids(y,j['regime'],101)
    with np.load(d/'predictions.npz') as a:
        assert np.array_equal(ids,a['ids']) and np.array_equal(y[ids],a['labels'])
        for name,score in s['scores'].items():
            z=a[name+'_logits'];assert z.shape==(11005,35) and np.isfinite(z).all()
            assert metrics(a['labels'],z.argmax(1),35)==score
    return s

def worker(path):
    policy();fp=freeze();gpu=os.environ['CUDA_VISIBLE_DEVICES']
    v=json.loads((OUT/f'VALIDATED_gpu{gpu}.json').read_text());assert v['passed'] and v['fingerprint']==fp
    cal=torch.load(CAL,map_location='cpu',weights_only=False)
    caches=json.loads((OUT/'FEATURES_READY.json').read_text());assert caches['fingerprint']==fp
    y=np.asarray([r['label'] for r in prepare_splits('speech')['roles']['test']])
    for j in json.loads(Path(path).read_text()):
        dest=folder(j)
        if (dest/'summary.json').exists():audit(j,fp);continue
        entry=next(e for e in caches['entries'] if (e['corruption'],e['level'])==(j['corruption'],j['level']))
        assert digest(entry['path'])==entry['sha256'];data=np.load(entry['path'],mmap_mode='r')
        seed_all(101);adapter=build(j['method'],'speech',0,cal)
        ids=ordered_ids(y,j['regime'],101);native=[];hybrid=[];source=[];priors=[];times=[]
        dest.mkdir(parents=True,exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        for start in range(0,len(ids),64):
            x=torch.from_numpy(np.array(data[ids[start:start+64]],copy=True)).cuda()
            torch.cuda.synchronize();t=time.perf_counter()
            with torch.no_grad():z=adapter(x)
            torch.cuda.synchronize();times.append(time.perf_counter()-t)
            assert torch.isfinite(z).all(),(key(j),start)
            native.append(z.detach().cpu().numpy())
            if j['method']=='ccn':
                with torch.no_grad():
                    q=adapter.last['prior'];adapter.corrector.configure('hybrid',q);hz=adapter.corrector.model(x)
                    adapter.corrector.configure('source');sz=adapter.corrector.model(x)
                    assert torch.isfinite(hz).all() and torch.isfinite(sz).all()
                    hybrid.append(hz.cpu().numpy());source.append(sz.cpu().numpy());priors.append(q.cpu().numpy())
            if (start//64)%25==0:
                atomic(OUT/f'worker_gpu{gpu}.json',dict(job=key(j),clips_completed=start+len(x),clips_expected=11005,updated_utc=now()))
        for value in state_of(adapter).values():
            if value.is_floating_point():assert torch.isfinite(value).all(),(key(j),'Nonfinite final state')
        raw=dict(ids=ids,labels=y[ids],native_logits=np.concatenate(native),batch_seconds=np.array(times))
        if j['method']=='ccn':raw.update(hybrid_shared_prior_logits=np.concatenate(hybrid),source_shared_input_logits=np.concatenate(source),internal_priors=np.stack(priors))
        scores={name[:-7]:metrics(y[ids],z.argmax(1),35) for name,z in raw.items() if name.endswith('_logits')}
        temp=dest/'predictions.tmp.npz';np.savez_compressed(temp,**raw);temp.replace(dest/'predictions.npz')
        s=dict(complete=True,job=j,fingerprint=fp,source_sha256=digest(MODEL),feature_sha256=entry['sha256'],raw_sha256=digest(dest/'predictions.npz'),physical_gpu=gpu,scores=scores,adapter_seconds=sum(times),peak_allocated_bytes=torch.cuda.max_memory_allocated(),timing_qualification='Cached logmel adapter time; other GPUs active; not isolated end-to-end latency; attribution excluded from time but included in peak memory.',completed_utc=now())
        atomic(dest/'summary.json',s);audit(j,fp)
        print('COMPLETE',key(j),scores,flush=True)
        del adapter,raw,data,native,hybrid,source;gc.collect();torch.cuda.empty_cache()

def report():
    fp=freeze();records=[audit(j,fp) for j in jobs()];panels=[]
    for domain in ['clean','corrupted']:
        for r in CFG['regimes']:
            for method in [*CFG['methods'],'hybrid_shared_prior']:
                selected=[s for s in records if s['job']['regime']==r and (s['job']['corruption']=='clean')==(domain=='clean') and s['job']['method']==('ccn' if method=='hybrid_shared_prior' else method)]
                readout=method if method=='hybrid_shared_prior' else 'native'
                panels.append(dict(domain=domain,regime=r,method=method,conditions=len(selected),accuracy=float(np.mean([s['scores'][readout]['accuracy'] for s in selected])),macro_f1=float(np.mean([s['scores'][readout]['macro_f1'] for s in selected]))))
    result=dict(complete=True,full_raw_audit=True,completed=48,expected=48,fingerprint=fp,protocol=CFG,panels=panels,records=records,completed_utc=now())
    atomic(OUT/'aggregate.json',result)
    lines=['# Speech Commands V2 audio pilot','', 'CNN14, one source checkpoint, all 11,005 official test clips; batch64; seed101. Clean is separate. Three generated DHAuDS-style corruption families at level2, not the complete audio benchmark. Native outputs only; no output EM. Frozen transferred adapter settings. Descriptive evidence, no broad robustness or significance claim.','', '|Domain|Order|Method|Accuracy %|Macro-F1 %|Streams|','|---|---|---|---:|---:|---:|']
    for p in panels:lines.append(f"|{p['domain']}|{p['regime']}|{p['method']}|{100*p['accuracy']:.2f}|{100*p['macro_f1']:.2f}|{p['conditions']}|")
    lines+=['','## Per-corruption results','', '|Corruption|Order|Method|Accuracy %|Macro-F1 %|','|---|---|---|---:|---:|']
    for s in records:
        j=s['job']
        for name,score in s['scores'].items():lines.append(f"|{j['corruption']}|{j['regime']}|{j['method']} / {name}|{100*score['accuracy']:.2f}|{100*score['macro_f1']:.2f}|")
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    atomic(OUT/'COMPLETE.json',dict(complete=True,jobs=48,aggregate_sha256=digest(OUT/'aggregate.json'),report_sha256=digest(OUT/'REPORT.md'),fingerprint=fp,completed_utc=now()))

def idle(g):
    value=subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return int(value[0])<5 and int(value[1])<100

def queue():
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
    qlock=(OUT/'queue.lock').open('a');fcntl.flock(qlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now(),authorization=CFG['authorization']))
    fp=freeze();active={};locks={};aux=None
    def status(stage):
        done=sum((folder(j)/'summary.json').exists() for j in jobs())
        atomic(OUT/'progress.json',dict(stage=stage,completed=done,expected=48,active={str(g):p.pid for g,(p,log) in active.items()},updated_utc=now()))
    def launch(stage,g,args=[]):
        log=(LOG/f'{stage}_gpu{g}.log').open('a')
        p=subprocess.Popen([sys.executable,'-u','-m','audio_pilot_v2.run',stage,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
        return p,log
    try:
        # New scope does not resume either suspended legacy audio queue/download.
        for g in CFG['gpu_candidates']:
            if not idle(g):continue
            lock=(ROOT/f'results/note_paper_v1/gpu_{g}.lock').open('a')
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:lock.close();continue
            locks[g]=lock
        assert locks,'No idle authorized GPU; no work dispatched'
        for g in locks:
            marker=OUT/f'VALIDATED_gpu{g}.json'
            if marker.exists():
                v=json.loads(marker.read_text());assert v['passed'] and v['fingerprint']==fp
            else:active[g]=launch('validate',g)
        while active:
            status('source_only_validation')
            for g,(p,log) in list(active.items()):
                if p.poll() is not None:
                    log.close();assert p.returncode==0,f'Validation failed GPU{g}; see log'
                    del active[g]
            time.sleep(5)
        if not (OUT/'FEATURES_READY.json').exists():
            g=next(iter(locks));p,log=launch('prepare',g);aux=(p,log)
            while p.poll() is None:status('preparing_shared_feature_caches');time.sleep(5)
            log.close();aux=None;assert p.returncode==0,'Cache preparation failed'
        pending=[]
        for j in jobs():
            if (folder(j)/'summary.json').exists():audit(j,fp)
            else:pending.append(j)
        for index,g in enumerate(locks):
            assigned=pending[index::len(locks)]
            if not assigned:continue
            path=OUT/f'dispatch_gpu{g}.json';atomic(path,assigned);active[g]=launch('worker',g,['--jobs',str(path)])
        while active:
            status('evaluating')
            for g,(p,log) in list(active.items()):
                if p.poll() is not None:
                    log.close();assert p.returncode==0,f'Worker failed GPU{g}; see log'
                    del active[g]
            time.sleep(5)
        status('auditing');report();status('complete')
    except BaseException:
        atomic(OUT/'FAILURE.json',dict(traceback=traceback.format_exc(),updated_utc=now()))
        for p,log in list(active.values())+([aux] if aux else []):
            if p.poll() is None:p.terminate();p.wait(timeout=30)
            log.close()
        status('failed');raise
    finally:
        for lock in locks.values():lock.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['queue','validate','prepare','worker','report']);ap.add_argument('--jobs');a=ap.parse_args()
    if a.stage=='worker':worker(a.jobs)
    else:globals()[a.stage]()
