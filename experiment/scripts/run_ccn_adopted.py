"""Versioned adopted CCN and subsequent ablations; frozen local code reused."""
import os,sys,json,hashlib,argparse,time,datetime
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
R=Path(__file__).resolve().parents[1];M=R/'reference/ccn_final_output_v1';H=M/'outputs/research'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from core import setup,obtain_predictor,corrupt_data,tensor_images,estimate_prior,sha256
from evaluate import indices_for
from balanced_warmup import BalancedWarmup,correct
from final_output_calibration import calibrate_output
from src.vision_study import stream_indices
CFG=json.loads((M/'config.json').read_text());OUT=R/'results/ccn_final_output_v1'
REUSE={r['key']:r for r in json.loads((M/'pilot_reuse/manifest.json').read_text())}

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def key(j):return '__'.join(str(j[k]) for k in ['dataset','architecture','corruption','severity','regime','seed'])
def atomic(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.pending.json');t.write_text(json.dumps(obj,indent=2));t.replace(p)
def save(p,**a):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.pending.npz');np.savez_compressed(t,**a);t.replace(p)
def digest_array(a):return hashlib.sha256(a.astype(np.int64).tobytes()).hexdigest()
def scores(p,y):
 c=np.bincount(y);hits=np.bincount(y,weights=(p==y),minlength=len(c));return dict(accuracy=float((p==y).mean()),balanced_accuracy=float(np.mean(hits[c>0]/c[c>0])))
def fingerprint():
 h=hashlib.sha256()
 for p in [M/'package_manifest.json',M/'config.json',M/'attribution_addendum.json',Path(__file__)]:h.update(p.read_bytes())
 return h.hexdigest()
IDENTITY=fingerprint()
def verify(path):
 row=json.loads(path.read_text());assert row['fingerprint']==IDENTITY
 raw=Path(row['raw_path']);assert sha256(raw)==row['raw_sha256']
 with np.load(raw) as a:
  assert digest_array(a['indices'])==row['stream_sha256']
  for name,m in row['metrics'].items():assert abs(scores(a[name],a['labels'])['accuracy']-m['accuracy'])<1e-12
 return row
def save_row(path,j,raw,metrics,reused=False,**extra):
 with np.load(raw) as a:
  ids=a['indices'];y=a['labels'];assert len(ids)==len(y)
  row=dict(job=j,fingerprint=IDENTITY,complete=True,reused_local_pilot=reused,raw_path=str(raw),raw_sha256=sha256(raw),samples=len(y),stream_sha256=digest_array(ids),labels_sha256=digest_array(y),metrics={n:scores(v,y) for n,v in metrics.items()},completed_utc=now(),**extra)
 atomic(path,row);verify(path);return row
def data(j):
 x,y=corrupt_data(j['dataset'],j['corruption'],0 if j['corruption']=='clean' else j['severity']);ids=stream_indices(y,indices_for(y,'test',0),j['regime'],j['seed']);return x,y,ids
def temps(j):
 name=j['dataset']+'_'+j['architecture'];return CFG['warmup_temperatures'][name],CFG['output_temperatures'][name]

@torch.inference_mode()
def primary(j,p,w):
 name=key(j);path=OUT/'primary'/name/'summary.json'
 if path.exists():return verify(path)
 if name in REUSE:
  meta=REUSE[name];raw=M/'pilot_reuse'/(name+'.npz');assert sha256(raw)==meta['raw_sha256']
  with np.load(raw) as a:pred=a['primary'].copy();assert digest_array(a['indices'])==meta['stream_sha256']
  return save_row(path,j,raw,{'primary':pred},True,local_provenance=meta,target_forwards=0)
 x,y,ids=data(j);w.reset();tw,to=temps(j);zs=[];qs=[];qu=[];qo=[];pred=[];sizes=[];start=time.time()
 for at in range(0,len(ids),64):
  ix=ids[at:at+64];images=tensor_images(x[ix],j['dataset']);warm=w.predict(images)
  q=estimate_prior(warm/tw,len(ix),'em');q0=estimate_prior(warm,len(ix),'em')
  p.configure('ccn',len(ix),q,alpha=.5);z=p.model(images)
  # Match the validated local candidate's CPU float64 postprocessing exactly.
  adjusted,outq=calibrate_output(z.cpu().double(),len(ix),to)
  pred.append(adjusted.argmax(-1).numpy());zs.append(z.cpu().numpy());qs.append(q.cpu().numpy());qu.append(q0.cpu().numpy());qo.append(outq.numpy());sizes.append(len(ix))
  w.update(images,warm)
 raw=path.parent/'predictions.npz';pred=np.concatenate(pred)
 save(raw,indices=ids,labels=y[ids],batch_sizes=np.asarray(sizes),primary=pred,ccn_logits=np.concatenate(zs),internal_priors=np.concatenate(qs),uncalibrated_internal_priors=np.concatenate(qu),output_priors=np.concatenate(qo))
 return save_row(path,j,raw,{'primary':pred},False,wall_seconds=time.time()-start,timing_note='Pipeline wall time, not an isolated latency benchmark')

@torch.inference_mode()
def ablations(j,p):
 name=key(j);path=OUT/'ablations'/name/'summary.json'
 if path.exists():return verify(path)
 main=verify(OUT/'primary'/name/'summary.json')
 with np.load(main['raw_path']) as z:a={k:z[k].copy() for k in z.files}
 x,y,ids=data(j);assert np.array_equal(ids,a['indices']) and np.array_equal(y[ids],a['labels'])
 tw,to=temps(j);preds={k:[] for k in ['no_output_em','no_output_calibration','no_internal_calibration','hybrid_warmup','ccn_shared_output','hybrid_normalization_native','hybrid_normalization_shared_output','hybrid_normalization_refined_output','source_normalization_native','source_normalization_shared_output']};start=time.time();at=0
 if main['reused_local_pilot']:
  controls=np.load(M/'pilot_shared_controls'/(name+'.npz'));assert np.array_equal(controls['indices'],ids)
 name_model=j['dataset']+'_'+j['architecture']
 for bi,b in enumerate(a['batch_sizes']):
  b=int(b);images=tensor_images(x[ids[at:at+b]],j['dataset']);q=torch.as_tensor(a['internal_priors'][bi:bi+1],device='cuda');q0=torch.as_tensor(a['uncalibrated_internal_priors'][bi:bi+1],device='cuda')
  if main['reused_local_pilot']:
   preds['no_output_em'].append(a['native'][at:at+b]);preds['no_output_calibration'].append(a['uncalibrated_output'][at:at+b])
   preds['ccn_shared_output'].append(controls['ccn_shared_output'][at:at+b])
  else:
   z=torch.as_tensor(a['ccn_logits'][at:at+b],dtype=torch.float64);preds['no_output_em'].append(z.argmax(-1).numpy());preds['no_output_calibration'].append(calibrate_output(z,b,1.)[0].argmax(-1).numpy())
   preds['ccn_shared_output'].append((z+q.cpu().double().clamp_min(1e-8).log()).argmax(-1).numpy())
  p.configure('ccn',b,q0,alpha=.5);z=p.model(images).cpu().double();preds['no_internal_calibration'].append(calibrate_output(z,b,to)[0].argmax(-1).numpy())
  # Original Hybrid preliminary pass with its already source-fitted temperature.
  p.configure('hybrid',b,images.new_full((1,p.nclass),1/p.nclass));warm=p.model(images)
  hq=estimate_prior(warm/CFG['hybrid_warmup_temperatures'][name_model],b,'em');p.configure('ccn',b,hq,alpha=.5)
  z=p.model(images).cpu().double();preds['hybrid_warmup'].append(calibrate_output(z,b,to)[0].argmax(-1).numpy())
  # Attribution uses the same PRE-normalization warmup prior for both branches.
  # T_out=1 for this pair, avoiding favoritism from CCN-fitted final calibration.
  p.configure('hybrid',b,q);z=p.model(images).cpu().double()
  preds['hybrid_normalization_native'].append(z.argmax(-1).numpy())
  preds['hybrid_normalization_shared_output'].append((z+q.cpu().double().clamp_min(1e-8).log()).argmax(-1).numpy())
  preds['hybrid_normalization_refined_output'].append(calibrate_output(z,b,to)[0].argmax(-1).numpy())
  p.configure('source',b);z=p.model(images).cpu().double()
  preds['source_normalization_native'].append(z.argmax(-1).numpy());preds['source_normalization_shared_output'].append((z+q.cpu().double().clamp_min(1e-8).log()).argmax(-1).numpy());at+=b
 assert at==len(ids)
 values={k:np.concatenate(v) for k,v in preds.items()};raw=path.parent/'predictions.npz'
 save(raw,indices=ids,labels=y[ids],batch_sizes=a['batch_sizes'],**values)
 return save_row(path,j,raw,values,False,primary_summary_sha256=sha256(OUT/'primary'/name/'summary.json'),reused_local_readouts=['no_output_em','no_output_calibration'] if main['reused_local_pilot'] else [],wall_seconds=time.time()-start)

@torch.inference_mode()
def preflight():
 checks=[]
 for meta in REUSE.values():
  j={k:meta[k] for k in ['dataset','architecture','corruption','severity','regime','seed']};x,y,ids=data(j)
  with np.load(M/'pilot_reuse'/(meta['key']+'.npz')) as a:
   assert np.array_equal(a['indices'],ids) and np.array_equal(a['labels'],y[ids]),meta['key']
  del x
 addendum=json.loads((M/'attribution_addendum.json').read_text())
 for record in addendum['existing_pilot_controls']:
  assert sha256(M/'pilot_shared_controls'/(record['key']+'.npz'))==record['raw_sha256']
 for ds in ['cifar10','cifar100']:
  p=obtain_predictor(ds,'resnet20');w=BalancedWarmup(ds,'resnet20')
  for regime in ['shuffled','class_sorted']:
   a=np.load(M/'probes'/(ds+'_'+regime+'.npz'));j=dict(dataset=ds,architecture='resnet20',corruption='gaussian_noise',severity=5,regime=regime,seed=101)
   x,y,ids=data(j);assert np.array_equal(ids[:192],a['indices']) and np.array_equal(y[ids[:192]],a['labels'])
   w.reset();tw,to=temps(j);maxerr=0.;mismatch=0
   for at in range(0,192,64):
    images=tensor_images(x[ids[at:at+64]],ds);warm=w.predict(images);native,_,_=correct(p,images,warm,tw)
    for z,expected in [(warm,a['warmup_logits'][at:at+64]),(native,a['ccn_logits'][at:at+64])]:
     err=float(np.max(np.abs(z.cpu().numpy()-expected)));maxerr=max(err,maxerr);np.testing.assert_allclose(z.cpu().numpy(),expected,rtol=2e-4,atol=2e-4)
    pred=calibrate_output(native.cpu().double(),64,to)[0].argmax(-1).numpy();mismatch+=int((pred!=a['primary'][at:at+64]).sum());w.update(images,warm)
   assert mismatch==0,(ds,regime,mismatch)
   checks.append(dict(dataset=ds,regime=regime,examples=192,max_logit_error=maxerr,primary_prediction_mismatches=mismatch));print('PARITY',checks[-1],flush=True)
  del p,w;torch.cuda.empty_cache()
 atomic(R/'manifests/ccn_final_output_preflight.json',dict(passed=True,fingerprint=IDENTITY,checks=checks,checked_utc=now(),note='Small cross-device parity checks only; no benchmark condition rerun.'))

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--jobs');ap.add_argument('--phase',choices=['primary','ablations']);ap.add_argument('--preflight',action='store_true');args=ap.parse_args();setup();torch.use_deterministic_algorithms(True)
 if args.preflight:preflight()
 else:
  jobs=json.loads(Path(args.jobs).read_text());cache={}
  for j in jobs:
   ds=j['dataset']
   if ds not in cache:
    p=obtain_predictor(ds,j['architecture']);p.model.requires_grad_(False);cache[ds]=(p,BalancedWarmup(ds,j['architecture']) if args.phase=='primary' else None)
   p,w=cache[ds];r=primary(j,p,w) if args.phase=='primary' else ablations(j,p);print('DONE',args.phase,key(j),r['metrics'],flush=True)
