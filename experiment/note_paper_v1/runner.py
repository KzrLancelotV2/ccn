"""Native NOTE, independent output-EM, and frozen-IABN source readouts."""
import argparse,gc,time
import torch
from .common import *
from .models import trained,adapter
from .data import ordered,rgb
from .evidence import *
from .validation import validate

def predict_segment(j,c,net,adapt):
 from src.normalization import output_em
 v=0 if c=='clean' else 5 if j['phase']=='transition' else j['severity']
 images,y,ids=ordered(j['profile'],c,v,j['regime'],j['seed']);labels=y[ids]
 for b in baseline(j):assert b['stream_sha256']==ahash(ids)
 match_other_stream(j,ids,labels)
 x=rgb(images,ids);parts=[];frozen=[];trace=[];sizes=[]
 for lo in range(0,len(ids),64):
  hold();xx=x[lo:lo+64]
  with torch.no_grad():source_z=net(xx)
  note_z=adapt(xx);parts.append(note_z.cpu());frozen.append(source_z.cpu());sizes.append(len(xx));trace.append(adapt.mem.get_occupancy_per_class())
 z=torch.cat(parts);sz=torch.cat(frozen)
 # Common output-EM is a separate readout on CPU, identical arithmetic during audit.
 def em(a):return torch.cat([output_em(a[t:t+64].double()).argmax(1) for t in range(0,len(a),64)]).numpy()
 a=dict(note_logits=z.numpy(),iabn_source_logits=sz.numpy(),note=z.argmax(1).numpy(),iabn_source=sz.argmax(1).numpy(),note_output_em=em(z),iabn_source_output_em=em(sz),labels=labels,indices=ids,batch_sizes=np.asarray(sizes,dtype=np.int64),memory_occupancies=np.asarray(trace,dtype=np.int64))
 r=dict(corruption=c,samples=len(ids),stream_sha256=ahash(ids),labels_sha256=ahash(labels),metrics={n:metrics(a[n],labels) for n in READOUTS},updates_after=adapt.updates)
 arrays_valid(a,r,profile(j['profile'])['classes']);del x;return a,r

def run(j,fp,net):
 hold();d=directory(j)
 if (d/'summary.json').exists():return verify(j,fp)
 names=segments(j) if j['phase']=='transition' else [j['corruption']]
 total=sum(len(ordered(j['profile'],c,0 if c=='clean' else 5 if j['phase']=='transition' else j['severity'],j['regime'],j['seed'])[2]) for c in names)
 seed(j['seed']);adapt=adapter(j['profile'],net,total);seed(j['seed']);start=time.perf_counter();arrays={};ss=[]
 for i,c in enumerate(names):
  a,r=predict_segment(j,c,net,adapt)
  if j['phase']=='transition':
   cj=control_job(j,c);cm=verify(cj,fp,check_stream=False);r['reset_raw_sha256']=cm['raw_sha256']
   with np.load(directory(cj)/'predictions.npz',allow_pickle=False) as cz:
    assert np.array_equal(a['indices'],cz['indices']) and np.array_equal(a['labels'],cz['labels'])
    for n in READOUTS:
     a['reset_'+n]=cz[n].copy()
     if i==0:assert np.array_equal(a[n],cz[n]),'First clean replay failed'
   arrays.update({str(i)+'_'+k:v for k,v in a.items()});ss.append(r)
  else:arrays=a;ss=[r]
 torch.cuda.synchronize();assert adapt.seen==total and adapt.updates==total//64
 save_npz(d/'predictions.npz',**arrays)
 m=dict(complete=True,job=j,fingerprint=fp,model_sha256=source_complete(j['profile'])['model_sha256'],raw_sha256=sha(d/'predictions.npz'),samples=total,updates=adapt.updates,seconds=time.perf_counter()-start,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],completed_utc=now(),timing_qualification='Concurrent campaign wall time, not isolated latency.')
 if j['phase']=='transition':m['segments']=ss
 else:m.update(ss[0])
 atomic(d/'summary.json',m);verify(j,fp,check_stream=False,check_em=True)
 print(json.dumps(dict(job=j,samples=total,seconds=m['seconds'],complete=True)),flush=True);del adapt,arrays;gc.collect();torch.cuda.empty_cache();return m

def main():
 p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);args=p.parse_args();setup();fp=eval_identity();js=json.loads(Path(args.jobs).read_text());names={j['profile'] for j in js};assert len(names)==1;name=names.pop();validate(name);net=trained(name);net.requires_grad_(False)
 for j in js:run(j,fp,net)

if __name__=='__main__':main()
