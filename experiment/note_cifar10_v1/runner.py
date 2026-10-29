"""One adapter reset per frozen stream; labels only enter saved evaluation metrics."""
import argparse,csv,gc,time
import torch
from .common import *
from .port import Note

def references():
 path=REFERENCE/'cifar_native_per_condition.csv'
 assert sha(path)=='2d9489362a319a5c8abeb3586abe8fb531aec0edace07d97eb856bf830740a48'
 rows=list(csv.DictReader(path.open()));out={}
 for r in rows:
  if r['dataset']!='cifar10' or r['architecture']!='resnet20':continue
  j={k:(int(r[k]) if k in ['severity','seed'] else r[k]) for k in ['corruption','severity','regime','seed']}
  out.setdefault(key(j),[]).append(r)
 assert len(out)==684 and all(len(v)==10 for v in out.values())
 return out

def run(j,fingerprint,refs):
 from src.vision_study import evaluation_data,stream_indices
 hold();path=OUT/'conditions'/key(j)
 if (path/'summary.json').exists():return verify(j,fingerprint)
 data,y,base=evaluation_data('cifar10',j['corruption'],j['severity']);ids=stream_indices(y,base,j['regime'],j['seed']);labels=y[ids]
 assert all(r['stream_sha256']==ahash(ids) for r in refs[key(j)])
 seed_all(j['seed']);adapter=Note(len(ids));seed_all(j['seed'])
 x=torch.from_numpy(np.array(data.images[ids],copy=True)).permute(0,3,1,2).float().cuda().div_(255)
 torch.cuda.synchronize();start=time.perf_counter();parts=[];trace=[]
 for i in range(0,len(x),64):
  hold();parts.append(adapter(x[i:i+64]).cpu());trace.append(adapter.mem.get_occupancy_per_class())
 torch.cuda.synchronize();seconds=time.perf_counter()-start
 z=torch.cat(parts).numpy();pred=z.argmax(1)
 assert np.isfinite(z).all() and adapter.updates==len(ids)//64
 path.mkdir(parents=True,exist_ok=True);tmp=path/f'predictions.{os.getpid()}.tmp.npz'
 np.savez_compressed(tmp,logits=z,predictions=pred,labels=labels,indices=ids,memory_occupancies=np.asarray(trace,dtype=np.int64));tmp.replace(path/'predictions.npz')
 r=dict(complete=True,job=j,fingerprint=fingerprint,samples=len(ids),updates=adapter.updates,metrics=metrics(pred,labels),stream_sha256=ahash(ids),labels_sha256=ahash(labels),raw_sha256=sha(path/'predictions.npz'),inference_wall_seconds=seconds,timing_qualification='Throughput diagnostic; concurrent workers on separate GPUs share CPU and storage. Not isolated latency.',physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],completed_utc=now())
 atomic(path/'summary.json',r);verify(j,fingerprint);print(json.dumps(r),flush=True)
 del adapter,x,parts,z;gc.collect();torch.cuda.empty_cache()
 return r

def main():
 p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);args=p.parse_args();setup();fp=identity();refs=references()
 for j in json.loads(Path(args.jobs).read_text()):run(j,fp,refs)
if __name__=='__main__':main()
