"""Finite, source-validated G-FRET pilot. Never sends labels to the adapter."""
import csv, fcntl, hashlib, json, os, random, subprocess, time, traceback
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import numpy as np
import torch
from .official import ROOT, UPSTREAM, build
from .validation import checked_forward

PKG = Path(__file__).parent
OUT = ROOT/'results/gfret_cifar10_v1'
CFG = json.loads((PKG/'protocol.json').read_text())
REF = ROOT/'results/paper_followup_v1/supplement/cifar_native_per_condition.csv'

def now(): return datetime.now(timezone.utc).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ahash(a): return hashlib.sha256(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()
def atomic(p, r):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(r, indent=2)); tmp.replace(p)
def metric(p, y):
    counts = np.bincount(y, minlength=10)
    correct = np.bincount(y, weights=p==y, minlength=10)
    return dict(accuracy=float(np.mean(p==y)), balanced_accuracy=float(np.mean(correct[counts>0]/counts[counts>0])))
def key(j): return '__'.join(str(j[k]) for k in ['corruption','severity','regime','seed'])
def jobs():
    return [dict(corruption=c, severity=1 if c=='clean' else 5, regime=r, seed=101)
            for c in ['clean']+CFG['corruptions'] for r in CFG['regimes']]
def setup():
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    random.seed(101); np.random.seed(101); torch.manual_seed(101)
def stage(name, **kw):
    r=dict(stage=name, updated_utc=now(), **kw)
    atomic(OUT/'progress.json', r); print(json.dumps(r), flush=True)

def references():
    # This export includes CURRENT native CCN, not the original uncalibrated CCN.
    assert sha(REF)=='2d9489362a319a5c8abeb3586abe8fb531aec0edace07d97eb856bf830740a48'
    rows=list(csv.DictReader(REF.open())); refs=defaultdict(dict)
    for r in rows:
        if r['dataset']!='cifar10' or r['architecture']!='resnet20': continue
        if r['method'] not in ['ccn_current_native','tent','batch_bn','source']: continue
        j={k:int(r[k]) if k in ['severity','seed'] else r[k] for k in ['corruption','severity','regime','seed']}
        if j not in jobs(): continue
        refs[key(j)][r['method']]=r
    assert len(refs)==48 and all(len(v)==4 for v in refs.values())
    # Reaudit current CCN's raw predictions. Other controls come from the previously
    # raw-audited, hash-pinned export; do not replace migrated legacy imports.
    for rs in refs.values():
        r=rs['ccn_current_native']; p=Path(r['evidence'])
        assert sha(p)==r['evidence_sha256']
        s=json.loads(p.read_text()); raw=Path(s['raw_path']); assert sha(raw)==s['raw_sha256']
        with np.load(raw, allow_pickle=False) as z:
            got=metric(z['no_output_em'], z['labels'])
            for k,v in got.items(): assert abs(v-float(r[k]))<1e-12
            assert ahash(z['indices'])==r['stream_sha256']
    atomic(OUT/'saved_controls.json',dict(source_csv_sha256=sha(REF), rows=dict(refs),
        qualification='CCN raw files reaudited; other controls reused from hash-pinned previously raw-audited export.'))
    return refs

def freeze():
    paths=list(PKG.glob('*.py'))+[PKG/'protocol.json', REF]
    paths += [UPSTREAM/p for p in ['adapt_algorithm.py','unsupervise_adapt_corrupted.py']]
    paths += [ROOT/'src'/p for p in ['models.py','data.py','vision_study.py','baselines.py']]
    paths += [ROOT/'third_party/pytorch-cifar-models/pytorch_cifar_models/resnet.py',
              ROOT/'checkpoints/cifar10_resnet20-4118986f.pt']
    files={str(p.relative_to(ROOT)):sha(p) for p in paths}
    commit=subprocess.check_output(['git','-C',str(UPSTREAM.parent),'rev-parse','HEAD'],text=True).strip()
    assert commit==CFG['author_commit']
    if (OUT/'FROZEN.json').exists(): assert json.loads((OUT/'FROZEN.json').read_text())['files']==files
    else: atomic(OUT/'FROZEN.json',dict(protocol=CFG, files=files, author_commit=commit, frozen_utc=now(), before_target_evaluation=True))
    return sha(OUT/'FROZEN.json')

def validate(fp):
    from .validation import validate_source
    validate_source(fp)


def verify(j, fp, refs):
    p=OUT/'conditions'/key(j); r=json.loads((p/'summary.json').read_text())
    assert r['complete'] and r['fingerprint']==fp and r['job']==j
    assert sha(p/'predictions.npz')==r['raw_sha256']
    with np.load(p/'predictions.npz',allow_pickle=False) as z:
        assert np.isfinite(z['logits']).all() and np.isfinite(z['losses']).all()
        assert z['logits'].shape==(r['samples'],10)
        assert np.array_equal(z['logits'].argmax(1),z['predictions'])
        assert ahash(z['indices'])==r['stream_sha256'] and ahash(z['labels'])==r['labels_sha256']
        assert all(v['stream_sha256']==r['stream_sha256'] for v in refs[key(j)].values())
        for k,v in metric(z['predictions'],z['labels']).items(): assert abs(v-r['metrics'][k])<1e-12
    return r

def run_one(j, fp, refs):
    from src.models import vision_model
    from src.vision_study import evaluation_data, stream_indices
    p=OUT/'conditions'/key(j)
    if (p/'summary.json').exists(): return verify(j,fp,refs)
    data,y,base=evaluation_data('cifar10',j['corruption'],j['severity'])
    ids=stream_indices(y,base,j['regime'],j['seed'])
    assert all(v['stream_sha256']==ahash(ids) for v in refs[key(j)].values())
    torch.manual_seed(j['seed']); adapter=build(vision_model('cifar10','resnet20','cuda'))
    x=torch.from_numpy(np.array(data.images[ids],copy=True)).permute(0,3,1,2).float().cuda()/255
    parts=[]; occupancies=[]; losses=[]; start=time.perf_counter()
    for at in range(0,len(ids),64):
        if (OUT/'USER_HOLD.json').exists(): raise RuntimeError('User hold')
        z,loss_values=checked_forward(adapter,x[at:at+64])
        assert torch.isfinite(z).all()
        parts.append(z.cpu()); occupancies.append(torch.bincount(adapter.output_labels.argmax(1),minlength=10).cpu().numpy())
        losses.append(loss_values)
    logits=torch.cat(parts).numpy(); pred=logits.argmax(1); labels=y[ids]
    assert len(parts)==(len(ids)+63)//64
    p.mkdir(parents=True,exist_ok=True); temp=p/'predictions.tmp.npz'
    np.savez_compressed(temp, logits=logits,predictions=pred,indices=ids,labels=labels,
                        memory_occupancies=np.asarray(occupancies),losses=np.asarray(losses))
    temp.replace(p/'predictions.npz')
    r=dict(complete=True,job=j,fingerprint=fp,samples=len(ids),updates=len(parts),
           metrics=metric(pred,labels),stream_sha256=ahash(ids),labels_sha256=ahash(labels),
           raw_sha256=sha(p/'predictions.npz'),seconds=time.perf_counter()-start,
           device=torch.cuda.get_device_name(),completed_utc=now())
    atomic(p/'summary.json',r); del adapter,x; torch.cuda.empty_cache()
    return verify(j,fp,refs)

def report(fp,refs,require_complete=False):
    rows=[verify(j,fp,refs) for j in jobs() if (OUT/'conditions'/key(j)/'summary.json').exists()]
    if require_complete: assert len(rows)==48
    grouped={}; detailed=[]
    for split in ['corrupted','clean']:
        grouped[split]={}
        for regime in CFG['regimes']:
            chosen=[r for r in rows if (r['job']['corruption']=='clean')==(split=='clean') and r['job']['regime']==regime]
            if not chosen: continue
            means={'gfret':float(np.mean([r['metrics']['accuracy'] for r in chosen]))}
            for m in ['ccn_current_native','tent','batch_bn','source']:
                means[m]=float(np.mean([float(refs[key(r['job'])][m]['accuracy']) for r in chosen]))
            grouped[split][regime]=dict(conditions=len(chosen),accuracy=means,ccn_minus_gfret_pp=100*(means['ccn_current_native']-means['gfret']))
    for r in rows:
        d=dict(**r['job'],gfret=r['metrics']['accuracy'])
        d.update({m:float(v['accuracy']) for m,v in refs[key(r['job'])].items()}); detailed.append(d)
    if detailed:
        with (OUT/'per_condition.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(detailed[0])); w.writeheader(); w.writerows(detailed)
    result=dict(complete=len(rows)==48,new_raw_audit=True,controls_provenance='See saved_controls.json; CCN raw reaudit plus pinned previously audited baseline export',
                completed=len(rows),total=48,protocol=CFG,fingerprint=fp,results=grouped,updated_utc=now())
    atomic(OUT/'aggregate.json',result)
    lines=['# G-FRET CIFAR-10 pilot','',CFG['scope'],'',CFG['qualification'],'',
           'Accuracy percentages. Saved controls use the identical severity, seed, batch order and checkpoint. No CCN reruns.','']
    for split,gs in grouped.items():
        lines+=['## '+split,'','| Method | Shuffled | Class-sorted | Moderate |','|---|---:|---:|---:|']
        for m in ['gfret','ccn_current_native','tent','batch_bn','source']:
            lines.append('| '+m+' | '+' | '.join(f"{100*gs[r]['accuracy'][m]:.2f}" if r in gs else 'pending' for r in CFG['regimes'])+' |')
        lines+=['']
    lines+=['G-FRET returns the original classifier logits computed before its update, as in the official implementation. No output EM or target tuning.',
            'One stream seed and severity5 only. Our source checkpoint, input size, batch size and reset protocol differ from the published G-FRET experiment.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gl=(ROOT/'results/note_paper_v1/gpu_0.lock').open('a'); fcntl.flock(gl,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(OUT/'queue_owner.json',dict(pid=os.getpid(),started_utc=now()))
    try:
        fp=freeze(); atomic(OUT/'matrix.json',jobs()); refs=references()
        if (OUT/'COMPLETE.json').exists(): report(fp,refs,True); return
        status=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        g0=next(l for l in status.splitlines() if l.split(',')[0].strip()=='0').split(',')
        assert int(g0[1])<256 and int(g0[2])==0,'GPU occupied before validation; no work launched'
        setup(); stage('source_only_validation',completed=0,total=48); validate(fp)
        for j in jobs():
            stage('running',job=j,completed=sum((OUT/'conditions'/key(q)/'summary.json').exists() for q in jobs()),total=48)
            run_one(j,fp,refs)
            if j['regime']==CFG['regimes'][-1]: report(fp,refs)
        report(fp,refs,True)
        atomic(OUT/'COMPLETE.json',dict(complete=True,conditions=48,fingerprint=fp,
            files={n:sha(OUT/n) for n in ['REPORT.md','aggregate.json','per_condition.csv','saved_controls.json','VALIDATED.json','FROZEN.json']},completed_utc=now()))
        stage('complete',completed=48,total=48)
    except Exception as e:
        atomic(OUT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()))
        stage('failed',error=repr(e)); raise

if __name__=='__main__': main()
