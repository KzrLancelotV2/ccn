"""Label-independent, within-batch domain mixing using unchanged validated adapters."""
import argparse,gc,time
import torch
from .common import *

def names(j):return ['ccn','matched_hybrid','balanced_bn'] if j['group']=='ccn_bundle' else [j['group']]

def controls(j):
 selected=assignment(9000,j['seed']);preds={n:np.empty(9000,dtype=np.int64) for n in names(j)};metadata={};ids=labels=None
 for di,c in enumerate(CFG['families']):
  if j['group']=='note':
   from note_paper_v1 import common as nc,evidence as ne
   cj=dict(phase='main',profile=j['dataset']+'_resnet20',corruption=c,severity=5,regime=j['regime'],seed=j['seed']);m=ne.verify(cj,nc.eval_identity(),check_stream=False)
   with np.load(ne.directory(cj)/'predictions.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in ['indices','labels','note']}
   metadata[c]=dict(raw_sha256=m['raw_sha256'],model_sha256=m['model_sha256'])
  else:
   from transition_robustness_a100_v2.common import control,reference_dir
   a,m=control(j['dataset'],c,j['regime'],j['seed'],names(j));metadata[c]=dict(raw_sha256=m['raw_sha256'])
   if j['group'] in ['tent','eata','tribe']:
    p=reference_dir({k:j[k] for k in ['dataset','regime','seed','group']},c)/'summary.json';r=json.loads(p.read_text());metadata[c]=dict(summary_sha256=sha(p),raw_sha256=r['raw_sha256'],physical_gpu=r['physical_gpu'])
  if ids is None:ids=a['indices'];labels=a['labels']
  else:assert np.array_equal(ids,a['indices']) and np.array_equal(labels,a['labels'])
  mask=selected==di
  for n in preds:preds[n][mask]=a[n][mask]
 return ids,labels,preds,metadata

def assemble(arrays,ids,domain):
 result=np.empty((len(ids),)+arrays[0].shape[1:],dtype=arrays[0].dtype)
 for i,a in enumerate(arrays):
  where=domain==i;result[where]=a[ids[where]]
 return result

def materialize(ds,ids,labels,domain):
 core=install();arrays=[]
 for c in CFG['families']:
  x,y=core.corrupt_data(ds,c,5);assert np.array_equal(y[ids],labels);arrays.append(x)
 return assemble(arrays,ids,domain)

def run(j):
 if (directory(j)/'summary.json').exists():return verify(j,identity(),True)
 ids,y,reference,provenance=controls(j);domain=assignment(len(ids),j['seed']);pixels=materialize(j['dataset'],ids,y,domain);seed(j['seed'])
 from transition_robustness_v1.runner import Pipeline,raw_images
 if j['group']=='note':
  from note_paper_v1.models import trained,adapter
  from note_paper_v1.validation import validate
  name=j['dataset']+'_resnet20';validate(name);net=trained(name);p=adapter(name,net,len(ids));del net;seed(j['seed'])
 else:p=Pipeline(j['dataset'],j['group'],j['seed'])
 start=time.perf_counter();out={n:[] for n in names(j)}
 for lo in range(0,len(ids),64):
  hold();x=pixels[lo:lo+64]
  if j['group']=='note':
   z=p(raw_images(x));assert torch.isfinite(z).all();values={'note':z.argmax(1).cpu().numpy()}
  else:values,_=p(x)
  for n,v in values.items():out[n].append(v)
 if j['group']=='note':assert p.updates==140 and p.seen==9000
 arrays=dict(indices=ids,labels=y,corruption_assignment=domain,batch_sizes=np.minimum(64,np.arange(len(ids),0,-64)),**{n:np.concatenate(v) for n,v in out.items()},**{'homogeneous_'+n:v for n,v in reference.items()})
 result=finish(j,arrays,provenance,seconds=time.perf_counter()-start,input_pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),state_reset='Once at stream start; no domain resets',matched_control_qualification='Identical image/corruption/position, homogeneous adaptation context. Reused numerical environments are retained, not silently rerun.')
 del p;gc.collect();torch.cuda.empty_cache();print(json.dumps(dict(job=j,complete=True)),flush=True);return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);args=p.parse_args();setup();identity()
 for j in json.loads(Path(args.jobs).read_text()):run(j)
