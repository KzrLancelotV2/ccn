"""Source-only repair, gated EATA reevaluation, saved legacy comparisons."""
import argparse,csv,gc,json,math,os,sys,time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from tiny_v1 import common as tc
from tiny_v1 import benchmark as tb
from tiny_v1 import ports as tp
from paper_followup_v1 import common as pc
from paper_followup_v1 import backbone as mb
from src.baselines import official_modules,calibrate_fisher
from src.normalization import output_em
from src.data import cifar
from src.vision_study import evaluation_data,stream_indices

ROOT=Path(__file__).resolve().parents[1]
PKG=Path(__file__).resolve().parent
OUT=ROOT/'results/eata_fisher_fix_v1'
CFG=json.loads((PKG/'protocol.json').read_text())
sha,atomic,now,npz=pc.sha,pc.atomic,pc.now,pc.npz

@lru_cache(None)
def fingerprint():
    r=json.loads((OUT/'FROZEN.json').read_text())
    for rel,d in r['files'].items():assert sha(ROOT/rel)==d,rel
    return sha(OUT/'FROZEN.json')

def hold():assert not (OUT/'USER_HOLD.json').exists(),'User hold'
def setup():tc.setup(1701)
def model(scope):return tc.model() if scope=='tiny' else mb.model()
def old_fisher_path(scope):return (tc.CAL if scope=='tiny' else mb.CAL)/'fisher.pt'
def new_fisher_path(scope):return OUT/'source'/scope/'fisher.pt'
def get_fisher(scope,corrected=True):
    p=new_fisher_path(scope) if corrected else old_fisher_path(scope)
    if corrected:
        meta=json.loads((p.parent/'COMPLETE.json').read_text());assert meta['passed'] and meta['fingerprint']==fingerprint() and meta['fisher_sha256']==sha(p)
    return torch.load(p,map_location='cpu',weights_only=True)['fishers']
def cuda_fisher(fish):return {n:[v.cuda() for v in pair] for n,pair in fish.items()}

def build(scope,fish):
    _,eata,_,_,_=official_modules();net=eata.configure_model(model(scope));params,names=eata.collect_params(net)
    assert set(names)==set(fish)=={n for n,p in net.named_parameters() if p.requires_grad}
    for n,p in net.named_parameters():
        if n in fish:
            assert torch.equal(p.detach().cpu(),fish[n][1].cpu()),('anchor',n)
            assert fish[n][0].shape==p.shape and torch.isfinite(fish[n][0]).all() and (fish[n][0]>=0).all()
    opt=torch.optim.SGD(params,lr=.005,momentum=.9)
    assert {id(p) for g in opt.param_groups for p in g['params']}=={id(p) for p in params}
    return eata.EATA(net,opt,cuda_fisher(fish),fisher_alpha=1.,e_margin=.4*math.log(200 if scope=='tiny' else 10),d_margin=.4)

def source(scope):
    if scope=='tiny':
        data=tc.source_data();ids=np.asarray(json.loads((tc.CAL/'splits.json').read_text())['fisher'])
    else:
        data=cifar('cifar10',True);ids=np.asarray(torch.load(old_fisher_path(scope),map_location='cpu',weights_only=True)['indices'])
    assert len(ids)==len(set(ids.tolist()))==2000
    return data,ids

def source_loader(data,ids):return DataLoader(Subset(data,ids.tolist()),batch_size=64,shuffle=False,num_workers=0)

def author_fisher(net,loader):
    # Independent direct transcription of the released main.py accumulation loop.
    _,eata,_,_,_=official_modules();net=eata.configure_model(net);params,names=eata.collect_params(net)
    optimizer=torch.optim.SGD(params,lr=.001);fish={}
    for iteration,(x,unused) in enumerate(loader,1):
        z=net(x.cuda());pseudo=z.detach().argmax(1)
        torch.nn.functional.cross_entropy(z,pseudo).backward()
        for n,p in net.named_parameters():
            if p.grad is not None:
                v=p.grad.detach().clone().square()
                if iteration>1:v+=fish[n][0]
                if iteration==len(loader):v/=iteration
                fish[n]=[v,p.detach().clone()]
        optimizer.zero_grad()
    assert set(fish)==set(names)
    return fish

def prepare(scope):
    fp=fingerprint();folder=new_fisher_path(scope).parent;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETE.json').exists():get_fisher(scope);return
    data,old_ids=source(scope);ids=np.random.default_rng(1701).permutation(old_ids)
    np.testing.assert_array_equal(np.sort(old_ids),np.sort(ids))
    y=np.asarray(data.targets)
    classes=lambda ix:[len(set(y[ix[i:i+64]].tolist())) for i in range(0,len(ix),64)]
    old=get_fisher(scope,False)
    tc.seed(1701);net=model(scope);initial={n:p.detach().cpu().clone() for n,p in net.named_parameters()}
    fish=calibrate_fisher(net,source_loader(data,ids))
    assert all(torch.equal(p.detach().cpu(),initial[n]) for n,p in net.named_parameters()),'Fisher estimation changed source weights'
    fish={n:[v.cpu() for v in pair] for n,pair in fish.items()};del net;gc.collect();torch.cuda.empty_cache()
    tc.seed(1701);reference=author_fisher(model(scope),source_loader(data,ids));max_error=0.
    assert set(reference)==set(fish)==set(old)
    for n in fish:
        for a,b in zip(fish[n],reference[n]):
            torch.testing.assert_close(a,b.cpu(),rtol=0,atol=0);max_error=max(max_error,float((a-b.cpu()).abs().max()))
        assert torch.equal(fish[n][1],old[n][1])
        assert torch.isfinite(fish[n][0]).all() and (fish[n][0]>=0).all()
    del reference;gc.collect();torch.cuda.empty_cache()
    audit=build(scope,fish);assert audit.current_model_probs is None;del audit;gc.collect();torch.cuda.empty_cache()
    saved=dict(fingerprint=fp,fishers=fish,indices=ids.tolist(),old_indices=old_ids.tolist(),old_fisher_sha256=sha(old_fisher_path(scope)))
    path=new_fisher_path(scope);temp=path.with_suffix('.pending');torch.save(saved,temp);temp.replace(path)
    old_sum=sum(float(v[0].sum()) for v in old.values());new_sum=sum(float(v[0].sum()) for v in fish.values())
    atomic(folder/'COMPLETE.json',dict(passed=True,fingerprint=fp,scope=scope,fisher_sha256=sha(path),old_fisher_sha256=sha(old_fisher_path(scope)),
        unchanged_source_id_set=True,source_images=2000,batches=32,old_class_counts=classes(old_ids),new_class_counts=classes(ids),
        unchanged_anchors=True,parameters_unchanged=True,reference_loop_max_error=max_error,old_fisher_sum=old_sum,new_fisher_sum=new_sum,
        code_evidence='Pinned EATA main.py plus default if_shuffle=True and randomized source subset; correction fixed before target results.',completed_utc=now()))

def preflight(scope):
    fp=fingerprint();old=get_fisher(scope,False);new=get_fisher(scope);data,ids=source(scope)
    ids=np.random.default_rng(1701).permutation(ids)
    xs=[torch.stack([data[int(i)][0] for i in ix]).cuda() for ix in [ids[:64],ids[64:128],ids[-16:]]]
    runs=[];state=[]
    for original in [True,False]:
        tc.seed(101);p=(tp.build('eata') if scope=='tiny' else mb.baseline('eata')) if original else build(scope,old)
        tc.seed(101);zs=[]
        for x in xs:
            with torch.no_grad():z=p(x)
            assert torch.isfinite(z).all();zs.append(z.detach().cpu())
        runs.append(zs);state.append({n:v.detach().cpu().clone() for n,v in p.model.named_parameters() if v.requires_grad})
        del p;gc.collect();torch.cuda.empty_cache()
    for a,b in zip(*runs):torch.testing.assert_close(a,b,atol=0,rtol=0)
    for n in state[0]:torch.testing.assert_close(state[0][n],state[1][n],atol=0,rtol=0)
    corrected=[]
    for replay in range(2):
        tc.seed(101);p=build(scope,new);assert p.current_model_probs is None and not p.optimizer.state
        tc.seed(101);zs=[]
        for x in xs:
            with torch.no_grad():z=p(x)
            assert torch.isfinite(z).all();zs.append(z.detach().cpu())
        corrected.append(zs);del p;gc.collect();torch.cuda.empty_cache()
    for a,b in zip(*corrected):torch.testing.assert_close(a,b,atol=0,rtol=0)
    # First prediction cannot depend on a regularizer that acts after prediction.
    torch.testing.assert_close(runs[0][0],corrected[0][0],atol=0,rtol=0)
    atomic(OUT/f'preflight_{scope}_gpu{os.environ["CUDA_VISIBLE_DEVICES"]}.json',dict(passed=True,fingerprint=fp,source_sha256=sha(new_fisher_path(scope)),
        legacy_builder_logits_exact=True,legacy_builder_updated_parameters_exact=True,corrected_reset_exact=True,first_prediction_unchanged=True,checked_utc=now()))

def jobs():
    js=[]
    for j in tb.jobs('eata'):
        js.append(dict(scope='tiny',**j))
    for j in pc.backbone_jobs():
        if j['kind']=='eata':js.append(dict(scope='mobilenet',**j))
    assert len(js)==774
    return js
def pilot_jobs():return [j for j in jobs() if j['corruption'] in CFG['pilot']['corruptions'] and j['severity']==5 and j['regime'] in CFG['pilot']['regimes'] and j['seed']==101]
def key(j):return pc.key(j)
def path_for(j):return OUT/'conditions'/key(j)/'summary.json'

def old_result(j):
    scope=j['scope'];base={k:v for k,v in j.items() if k!='scope'}
    if scope=='tiny' and j['corruption']!='clean':
        row=tb.verify(base,sha(tc.OUT/'FROZEN.json'));path=tb.path_for(base)
    elif scope=='tiny':
        base={k:j[k] for k in ['method','regime','seed']};path=pc.path_for('clean',base);row=pc.verify(path,pc.identity())
    else:
        path=pc.path_for('backbone',base);row=pc.verify(path,pc.identity())
    with np.load(path.parent/'predictions.npz',allow_pickle=False) as a:arrays={k:a[k].copy() for k in ['indices','labels','batch_sizes',('eata' if scope=='mobilenet' else 'native')]}
    return row,path,arrays

def data_for(j):
    if j['scope']=='tiny':
        if j['corruption']=='clean':
            clean=pc.OUT/'clean';meta=json.loads((clean/'cohort.json').read_text())
            assert sha(clean/'labels_and_source.npz')==meta['labels_source_sha256']
            with np.load(clean/'labels_and_source.npz',allow_pickle=False) as z:y=z['labels'].copy()
            data=tc.Images(clean/'official_val.npy',y)
        else:data=tc.target_data(j['corruption'],j['severity']);y=np.asarray(data.targets)
        ids=stream_indices(y,np.arange(len(y)),j['regime'],j['seed'])
    else:
        data,y,base=evaluation_data('cifar10',j['corruption'],j['severity']);ids=stream_indices(y,base,j['regime'],j['seed'])
    return data,np.asarray(ids),np.asarray(y)[ids]

def metric(pred,y):return pc.metrics(pred,y)
def verify(j):
    p=path_for(j);r=json.loads(p.read_text());assert r['complete'] and r['job']==j and r['fingerprint']==fingerprint()
    assert r['fisher_sha256']==sha(new_fisher_path(j['scope'])) and sha(p.parent/'predictions.npz')==r['raw_sha256']
    old,oldpath,orig=old_result(j);assert r['legacy_summary_sha256']==sha(oldpath) and r['legacy_raw_sha256']==old['raw_sha256']
    with np.load(p.parent/'predictions.npz',allow_pickle=False) as z:
        for name in ['indices','labels','batch_sizes']:np.testing.assert_array_equal(z[name],orig[name])
        assert np.isfinite(z['logits']).all();np.testing.assert_array_equal(z['native'],z['logits'].argmax(-1))
        assert len(z['labels'])==int(z['batch_sizes'].sum())
        np.testing.assert_array_equal(z['legacy_native'],orig['eata' if j['scope']=='mobilenet' else 'native'])
        for n,m in r['metrics'].items():
            actual=metric(z[n],z['labels']);assert all(abs(m[k]-actual[k])<1e-12 for k in m)
    return r

def run(j):
    hold();fp=fingerprint()
    if path_for(j).exists():return verify(j)
    scope=j['scope'];gate=json.loads((OUT/f'preflight_{scope}_gpu{os.environ["CUDA_VISIBLE_DEVICES"]}.json').read_text())
    assert gate['passed'] and gate['fingerprint']==fp and gate['source_sha256']==sha(new_fisher_path(scope))
    old,oldpath,orig=old_result(j);data,ids,y=data_for(j)
    np.testing.assert_array_equal(ids,orig['indices']);np.testing.assert_array_equal(y,orig['labels'])
    fish=get_fisher(scope);tc.seed(j['seed']);p=build(scope,fish);tc.seed(j['seed'])
    if scope=='tiny':batches=(x.cuda(non_blocking=True) for x,unused in tc.loader(data,ids))
    else:batches=(mb.rgb(data,ids[at:at+64]) for at in range(0,len(ids),64))
    zs=[];sizes=[];trace=[];start=time.time()
    for x in batches:
        a=p.num_samples_update_1;b=p.num_samples_update_2
        with torch.no_grad():z=p(x)
        assert torch.isfinite(z).all()
        with torch.no_grad():
            probs=z.softmax(-1);entropy=-(probs*z.log_softmax(-1)).sum(-1).mean()
            drift=0.;penalty=0.
            for n,param in p.model.named_parameters():
                if n in p.fishers:
                    diff=(param-p.fishers[n][1]).square();drift+=float(diff.sum());penalty+=float((diff*p.fishers[n][0]).sum())
        trace.append(dict(batch=len(sizes),size=len(x),reliable=p.num_samples_update_1-a,selected=p.num_samples_update_2-b,
            mean_entropy=float(entropy),mean_confidence=float(probs.max(-1).values.mean()),predicted_classes=int(z.argmax(-1).unique().numel()),parameter_drift_l2=math.sqrt(drift),fisher_penalty=penalty))
        zs.append(z.detach().cpu().numpy());sizes.append(len(x))
    logits=np.concatenate(zs);native=logits.argmax(-1)
    # Output EM is batchwise, as in the original Tiny extension, never fed back.
    em=np.concatenate([output_em(torch.from_numpy(z).double()).argmax(-1).numpy() for z in zs])
    oldnative=orig['eata' if scope=='mobilenet' else 'native'];path=path_for(j);raw=path.parent/'predictions.npz'
    npz(raw,indices=ids,labels=y,batch_sizes=np.asarray(sizes),logits=logits,native=native,output_em=em,legacy_native=oldnative)
    at=0
    for row,n in zip(trace,sizes):
        row.update(corrected_accuracy=float((native[at:at+n]==y[at:at+n]).mean()),legacy_accuracy=float((oldnative[at:at+n]==y[at:at+n]).mean()));at+=n
    atomic(path,dict(complete=True,job=j,fingerprint=fp,fisher_sha256=sha(new_fisher_path(scope)),raw_sha256=sha(raw),
        legacy_summary_sha256=sha(oldpath),legacy_raw_sha256=old['raw_sha256'],metrics={n:metric(v,y) for n,v in [('native',native),('output_em',em),('legacy_native',oldnative)]},
        batch_trace=trace,seconds=time.time()-start,timing_scope='Concurrent diagnostic pipeline, not isolated latency',completed_utc=now()))
    del p;gc.collect();torch.cuda.empty_cache();return verify(j)

def report(pilot=False):
    js=pilot_jobs() if pilot else jobs();rows=[verify(j) for j in js];groups=[]
    for scope in CFG['scopes']:
        for domain in ['corruptions','clean']:
            for reg in ['shuffled','moderate','class_sorted']:
                rs=[r for r in rows if r['job']['scope']==scope and (r['job']['corruption']=='clean')==(domain=='clean') and r['job']['regime']==reg]
                if not rs:continue
                means={n:{k:float(np.mean([r['metrics'][n][k] for r in rs])) for k in ['accuracy','balanced_accuracy']} for n in ['native','legacy_native','output_em']}
                families=defaultdict(list)
                for r in rs:families[r['job']['corruption']].append(100*(r['metrics']['native']['accuracy']-r['metrics']['legacy_native']['accuracy']))
                ds=np.asarray([np.mean(v) for v in families.values()]);interval=None
                if not pilot and domain=='corruptions':
                    assert len(ds)==15;rng=np.random.default_rng(20261026);boot=ds[rng.integers(0,15,(10000,15))].mean(1);interval=np.quantile(boot,[.025,.975]).tolist()
                groups.append(dict(scope=scope,domain=domain,regime=reg,conditions=len(rs),means=means,delta_pp=float(ds.mean()),ci95_pp=interval))
    prefix='PILOT_' if pilot else ''
    result=dict(complete=True,full_raw_audit=True,pilot=pilot,fingerprint=fingerprint(),conditions=len(rows),groups=groups,
        correction='Only source order in Fisher estimation changed; no target-selected hyperparameters.',limits='Pilot is two corruptions, one seed, severity5; full coverage follows original per-model scope. Tiny transfers the CIFAR recipe. Correct preparation does not guarantee strong target performance.',completed_utc=now())
    atomic(OUT/(prefix+'aggregate.json'),result)
    lines=['# EATA source-Fisher ordering repair','',result['correction'],'','| Scope | Data | Order | Conditions | Original | Corrected | Change (pp) |','|---|---|---|---:|---:|---:|---:|']
    for g in groups:lines.append(f"| {g['scope']} | {g['domain']} | {g['regime']} | {g['conditions']} | {100*g['means']['legacy_native']['accuracy']:.2f} | {100*g['means']['native']['accuracy']:.2f} | {g['delta_pp']:+.2f} |")
    lines+=['',result['limits'],'','Original results remain intact. No claim of fixing all EATA performance problems follows from this correction.']
    (OUT/(prefix+'REPORT.md')).write_text('\n'.join(lines)+'\n')
    print(json.dumps(result),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',choices=CFG['scopes']);ap.add_argument('--preflight',choices=CFG['scopes']);ap.add_argument('--jobs');ap.add_argument('--report',action='store_true');ap.add_argument('--pilot',action='store_true');a=ap.parse_args();setup()
    if a.prepare:return prepare(a.prepare)
    if a.preflight:return preflight(a.preflight)
    if a.report:return report(a.pilot)
    for j in json.loads(Path(a.jobs).read_text()):
        r=run(j);print(json.dumps(dict(job=j,metrics=r['metrics'],seconds=r.get('seconds'))),flush=True)
if __name__=='__main__':main()
