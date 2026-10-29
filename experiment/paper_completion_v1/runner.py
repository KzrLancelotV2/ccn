"""New normalization branches using saved, fixed internal priors and native controls."""
import argparse,gc,time
import torch
from .common import *
from .components import patch,choose,use_stats,moments

def validate(ds,p):
 path=OUT/'validation'/f'components__{ds}__gpu{os.environ["CUDA_VISIBLE_DEVICES"]}.json'
 if path.exists():m=json.loads(path.read_text());assert m['passed'] and m['fingerprint']==identity();return
 core=install();x,y=core.clean_data(ds,True);proto=torch.load(core.prototype_path(ds,'resnet20'),map_location='cpu',weights_only=True);ids=np.asarray(proto['train_indices'][:104]);rows=[]
 with torch.no_grad():
  for lo,hi in [(0,64),(64,104)]:
   if hasattr(p.layers[0],'component'):choose(p,'full')
   im=core.tensor_images(x[ids[lo:hi]],ds);q=im.new_full((1,p.nclass),1/p.nclass);p.configure('ccn',len(im),q,alpha=.5);old=p.model(im).clone()
   if not hasattr(p.layers[0],'component'):patch(p)
   choose(p,'full');new=p.model(im);assert torch.equal(old,new)
   outputs={}
   for v in CFG['decomposition']['variants']:
    choose(p,v);z=p.model(im);assert torch.isfinite(z).all();outputs[v]=z.clone()
   for v in reversed(CFG['decomposition']['variants']):choose(p,v);assert torch.equal(p.model(im),outputs[v]),'Branch order affected state'
   p.configure('source',len(im));source=p.model(im).clone()
   for v in ['full']+CFG['decomposition']['variants']:
    choose(p,v);p.configure('ccn',len(im),q,alpha=0);torch.testing.assert_close(p.model(im),source,rtol=2e-5,atol=2e-5)
   rows.append(dict(batch_size=len(im),full_bitwise_parity=True,branch_order_independent=True,alpha_zero_source=True))
 choose(p,'full');atomic(path,dict(passed=True,source_only=True,dataset=ds,fingerprint=identity(),rows=rows,completed_utc=now()))

def run(j,p,stats):
 if (directory(j)/'summary.json').exists():return verify(j,identity(),True)
 core=install();ids,y,q,refs,provenance=saved(j);pixels,all_y=core.corrupt_data(j['dataset'],j['corruption'],0 if j['corruption']=='clean' else 5);assert np.array_equal(y,all_y[ids])
 outputs={v:[] for v in (CFG['decomposition']['variants'] if j['phase']=='decomposition' else variants())};start=time.perf_counter()
 with torch.no_grad():
  for bi,lo in enumerate(range(0,len(ids),64)):
   hold();im=core.tensor_images(pixels[ids[lo:lo+64]],j['dataset']);prior=torch.as_tensor(q[bi:bi+1],device='cuda');p.configure('ccn',len(im),prior,alpha=.5)
   for v in outputs:
    if j['phase']=='decomposition':use_stats(p,stats['original']);choose(p,v)
    else:choose(p,'full');use_stats(p,stats[v])
    z=p.model(im);assert torch.isfinite(z).all();outputs[v].append(z.argmax(1).cpu().numpy())
 use_stats(p,stats['original']);choose(p,'full');arrays=dict(indices=ids,labels=y,internal_priors=q,batch_sizes=np.minimum(64,np.arange(len(ids),0,-64)),**refs,**{n:np.concatenate(v) for n,v in outputs.items()})
 extra=dict(seconds=time.perf_counter()-start)
 if j['phase']=='moment_budget':extra['source_preparation_sha256']=sha(OUT/'source'/j['dataset']/'COMPLETE.json')
 result=finish(j,arrays,provenance,**extra);print(json.dumps(dict(job=j,complete=True,seconds=extra['seconds'])),flush=True);return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);args=p.parse_args();setup();identity();core=install();js=json.loads(Path(args.jobs).read_text());models={}
 for j in js:
  ds=j['dataset']
  if ds not in models:
   pred=core.obtain_predictor(ds,'resnet20');pred.model.requires_grad_(False);validate(ds,pred)
   if not hasattr(pred.layers[0],'component'):patch(pred)
   st={'original':{l.name:dict(mean=l.class_mean,second=l.class_second) for l in pred.layers}}
   if any(v['dataset']==ds and v['phase']=='moment_budget' for v in js):
    source_record(ds)
    for v in variants():st[v]={n:{k:a.cuda() for k,a in s.items()} for n,s in torch.load(OUT/'source'/ds/(v+'.pt'),map_location='cpu',weights_only=True)['stats'].items()}
   models[ds]=(pred,st)
  run(j,*models[ds])

if __name__=='__main__':main()
