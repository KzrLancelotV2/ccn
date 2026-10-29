"""Bounded test with NOTE's published IABN-trained source, separate from R20 port.
Launch after the shared-checkpoint queue, on idle GPUs0/1/3 only.
"""
import sys,subprocess,time,fcntl,argparse,copy,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from note_cifar10_v1.common import ROOT,OUT,CFG,UPSTREAM,now,sha,ahash,atomic,seed_all,setup,metrics,key,identity
from note_cifar10_v1.port import Note,reference,load,iabn
from note_cifar10_v1.validate import state_close,memory_equal
from src.vision_study import evaluation_data,stream_indices
from src.data import cifar
O=ROOT/'results/note_author_cifar10_v1';LOG=ROOT/'logs/note_author_cifar10_v1'
CP=ROOT/'checkpoints/note_author_cifar10/cifar10/Src/tgt_test/reproduce_src_0_iabn_k4/cp/cp_last.pth.tar'

def js():return [dict(corruption=c,severity=1 if c=='clean' else 5,regime=r,seed=101) for c in ['clean']+CFG['corruptions'] for r in ['shuffled','class_sorted']]
def model():
 mod=load('note_author_resnet',UPSTREAM/'models/ResNet.py');norm=load('note_author_norm',UPSTREAM/'utils/normalize_layer.py')
 net=iabn.convert_iabn(mod.ResNet18());net.load_state_dict(torch.load(CP,map_location='cpu',weights_only=True),strict=True)
 return torch.nn.Sequential(norm.get_normalize_layer('cifar10'),net).eval().cuda()
def fp():
 m=__import__('json').loads((O/'FROZEN.json').read_text())
 assert sha(Path(__file__))==m['script_sha256'] and sha(CP)==m['checkpoint_sha256'] and identity()==m['port_fingerprint']
 assert sha(UPSTREAM/'models/ResNet.py')==m['author_model_sha256'] and sha(UPSTREAM/'utils/normalize_layer.py')==m['author_preprocessing_sha256']
 return sha(O/'FROZEN.json')
def verify(j,f):
 import json,numpy as np
 p=O/'conditions'/key(j);r=json.loads((p/'summary.json').read_text());assert r['complete'] and r['job']==j and r['fingerprint']==f and sha(p/'predictions.npz')==r['raw_sha256']
 with np.load(p/'predictions.npz',allow_pickle=False) as a:
  assert np.isfinite(a['logits']).all() and a['logits'].shape==(9000,10) and np.array_equal(a['predictions'],a['logits'].argmax(1))
  assert ahash(a['indices'])==r['stream_sha256'] and ahash(a['labels'])==r['labels_sha256']
  for k,v in metrics(a['predictions'],a['labels']).items():assert abs(v-r['metrics'][k])<1e-12
 assert r['updates']==140
 return r

def worker(path):
 import numpy as np,json,os,gc
 setup();f=fp();seed_all(1701);net=model()
 # Validate the published architecture/checkpoint against unchanged author online loop.
 d=cifar('cifar10',True);ids=np.random.default_rng(1701).permutation(len(d.data))[:168]
 x=torch.from_numpy(d.data[ids].copy()).permute(0,3,1,2).float().cuda()/255
 seed_all(101);ref=reference(net,x)
 for i in range(1,len(x)+1):ref.train_online(i)
 rz=torch.cat(ref.outputs);seed_all(101);test=Note(len(x),net);z=torch.cat([test(x[i:i+64]) for i in range(0,len(x),64)])
 torch.testing.assert_close(z,rz,atol=1e-4,rtol=2e-5);assert torch.equal(z.argmax(1),rz.argmax(1));memory_equal(test.mem,ref.mem);err=state_close(test,ref)
 atomic(O/f"preflight_gpu_{os.environ['CUDA_VISIBLE_DEVICES']}.json",dict(passed=True,source_only=True,source_indices_sha256=ahash(ids),logit_max_abs=float((z-rz).abs().max()),state_max_abs=err,exact_memory=True,exact_argmax=True,completed_utc=now()))
 del x,ref,test,rz,z;gc.collect();torch.cuda.empty_cache()
 for j in json.loads(Path(path).read_text()):
  if (O/'USER_HOLD.json').exists():raise RuntimeError('User hold')
  p=O/'conditions'/key(j)
  if (p/'summary.json').exists():verify(j,f);continue
  d,y,base=evaluation_data('cifar10',j['corruption'],j['severity']);idx=stream_indices(y,base,j['regime'],101)
  seed_all(101);adapter=Note(len(idx),net);seed_all(101);parts=[]
  x=torch.from_numpy(np.array(d.images[idx],copy=True)).permute(0,3,1,2).float().cuda()/255
  start=time.time()
  for i in range(0,len(x),64):parts.append(adapter(x[i:i+64]).cpu())
  z=torch.cat(parts).numpy();pred=z.argmax(1);p.mkdir(parents=True,exist_ok=True)
  temp=p/f'predictions.{os.getpid()}.tmp.npz';np.savez_compressed(temp,indices=idx,labels=y[idx],predictions=pred,logits=z);temp.replace(p/'predictions.npz')
  r=dict(complete=True,job=j,fingerprint=f,samples=len(idx),updates=adapter.updates,metrics=metrics(pred,y[idx]),stream_sha256=ahash(idx),labels_sha256=ahash(y[idx]),raw_sha256=sha(p/'predictions.npz'),wall_seconds=time.time()-start,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],completed_utc=now())
  atomic(p/'summary.json',r);verify(j,f);print(json.dumps(r),flush=True)
  del adapter,x,z,parts;gc.collect();torch.cuda.empty_cache()

def report():
 import numpy as np,json
 f=fp();rows=[verify(j,f) for j in js()];panel={}
 for regime in ['shuffled','class_sorted']:
  a=[r for r in rows if r['job']['regime']==regime];panel[regime]=dict(corrupted_accuracy=float(np.mean([r['metrics']['accuracy'] for r in a if r['job']['corruption']!='clean'])),clean_accuracy=next(r['metrics']['accuracy'] for r in a if r['job']['corruption']=='clean'),corruptions=15,order_seed=101)
 r=dict(complete=True,conditions=32,architecture='author_NOTE_ResNet18',source_checkpoint_seed=0,source_trained_with_IABN=True,severity=5,ordering_seeds=[101],panels=panel,rows=rows,qualification='Published source recipe, same heldout data/stream construction as our pilot. Different backbone and checkpoint from main CCN; not a matched-backbone superiority comparison. Not a reproduction of paper Dirichlet streams or full10000 evaluation.',fingerprint=f,completed_utc=now())
 atomic(O/'aggregate.json',r);atomic(O/'COMPLETE.json',dict(complete=True,conditions=32,aggregate_sha256=sha(O/'aggregate.json'),completed_utc=now()))
 text=['# NOTE with its published IABN-trained source','',r['qualification'],'','15corruptions, severity5, orderseed101,9000heldout identities, published source seed0. Original author IABN/PBRS/HLoss,pre-update predictions,k4,lr1e-4,momentum.01,memory64,update64,effectiveWD.0005. No outputEM or tuning. Source-only equivalence gates passed before target inference.','','| Accuracy (%) | Shuffled | Class-sorted |','|---|---:|---:|',f"| Corrupted | {panel['shuffled']['corrupted_accuracy']*100:.2f} | {panel['class_sorted']['corrupted_accuracy']*100:.2f} |",f"| Clean | {panel['shuffled']['clean_accuracy']*100:.2f} | {panel['class_sorted']['clean_accuracy']*100:.2f} |",'']
 (O/'REPORT.md').write_text('\n'.join(text));print(json.dumps(panel),flush=True)

def main():
 import os,json
 O.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True)
 lock=(O/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for proc in Path('/proc').glob('[0-9]*'):
  try:argv=(proc/'cmdline').read_bytes().split(b'\0')
  except OSError:continue
  if b'--jobs' in argv and any(a.endswith(b'/note_author_pilot.py') for a in argv):raise RuntimeError('Surviving author-pilot worker '+proc.name)
 atomic(O/'queue_owner.json',dict(pid=os.getpid(),started_utc=now()))
 if not (O/'FROZEN.json').exists():
  settings={k:CFG[k] for k in ['author_commit','memory_size','update_every','iabn_k','skip_thres','bn_momentum','lr','weight_decay','weight_decay_reason','entropy_temperature','entropy_loss','prediction_timing','tail','output_em']}
  atomic(O/'FROZEN.json',dict(script_sha256=sha(Path(__file__)),checkpoint_sha256=sha(CP),port_fingerprint=identity(),author_model_sha256=sha(UPSTREAM/'models/ResNet.py'),author_preprocessing_sha256=sha(UPSTREAM/'utils/normalize_layer.py'),protocol=dict(jobs=js(),reason='Author-source validation following the common-checkpoint clean degradation; fixed source seed0 and all15corruptions,one orderseed101,both orders,severity5.',native_readout=True,method_settings=settings,architecture='NOTE_ResNet18',source_trained_with_IABN=True),before_author_target_evaluation=True,created_utc=now()))
 if (O/'COMPLETE.json').exists():report();return
 while not (OUT/'COMPLETE.json').exists():
  if (OUT/'FAILURE.json').exists():raise RuntimeError('Shared-checkpoint queue failed; no overlapping launch')
  if (O/'USER_HOLD.json').exists():raise RuntimeError('User hold')
  atomic(O/'progress.json',dict(stage='waiting_for_shared_checkpoint_suite',updated_utc=now()));time.sleep(20)
 time.sleep(5)
 stat=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
 gpus=[int(v[0]) for l in stat.splitlines() if (v:=[int(x.strip()) for x in l.split(',')])[0] in [0,1,3] and v[1]==0 and v[2]<256]
 assert gpus,'No idle A100'
 handles=[]
 try:
  for i,g in enumerate(gpus):
   subset=js()[i::len(gpus)];path=O/f'jobs_gpu_{g}.json';atomic(path,subset);log=(LOG/f'worker_gpu_{g}.log').open('a')
   p=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--jobs',str(path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g),'CUBLAS_WORKSPACE_CONFIG':':4096:8'});handles.append((p,log))
  while any(p.poll() is None for p,_ in handles):
   assert all(p.poll() in (0,None) for p,_ in handles),'Author NOTE worker failed'
   if (O/'USER_HOLD.json').exists():raise RuntimeError('User hold')
   atomic(O/'progress.json',dict(stage='author_source_pilot',completed=sum((O/'conditions'/key(j)/'summary.json').exists() for j in js()),total=32,updated_utc=now()));time.sleep(15)
  assert all(p.returncode==0 for p,_ in handles);report();atomic(O/'progress.json',dict(stage='complete',completed=32,total=32,updated_utc=now()))
 finally:
  for p,log in handles:
   if p.poll() is None:p.terminate();p.wait(timeout=30)
   log.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--jobs');args=p.parse_args()
 try:worker(args.jobs) if args.jobs else main()
 except Exception as e:
  atomic(O/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));raise
