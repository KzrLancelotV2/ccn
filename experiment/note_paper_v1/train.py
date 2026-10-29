"""Fixed 200-epoch IABN source fitting, no target-data reads or model selection."""
import argparse,copy,math,time,traceback
import torch
from torch.utils.data import DataLoader
from .common import *
from .models import fresh
from .data import Source

def optimizer(net):
 c=CFG['source'];return torch.optim.SGD(net.parameters(),lr=c['lr'],momentum=c['momentum'],weight_decay=c['weight_decay'],nesterov=c['nesterov'])

def train_step(net,opt,scheduler,x,y):
 z=net(x);loss=torch.nn.functional.cross_entropy(z,y)
 assert torch.isfinite(loss) and torch.isfinite(z).all(),'Nonfinite source training'
 opt.zero_grad();loss.backward();opt.step();scheduler.step();return float(loss.detach()),int((z.argmax(1)==y).sum())

def rng_state():
 s=np.random.get_state();return dict(python=random.getstate(),numpy=[s[0],s[1].tolist(),s[2],s[3],s[4]],torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def restore_rng(r):
 random.setstate(r['python']);s=r['numpy'];np.random.set_state((s[0],np.asarray(s[1],dtype=np.uint32),s[2],s[3],s[4]));torch.set_rng_state(r['torch']);torch.cuda.set_rng_state_all(r['cuda'])

def run(name):
 setup();hold();f=source_identity();out=source_dir(name);out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():source_complete(name);print('SOURCE_REUSED',name,flush=True);return
 from .source_gate import validate
 if not (out/'TRAINING_VALIDATED.json').exists():validate(name)
 seed(0);net=fresh(name).train();opt=optimizer(net);data=Source(name);steps=math.ceil(len(data)/128);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=200*steps)
 start_epoch=0;history=[];total_seconds=0.
 checkpoint=out/'latest.pt'
 if checkpoint.exists():
  state=torch.load(checkpoint,map_location='cpu',weights_only=True);assert state['source_fingerprint']==f and state['profile']==name
  net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);restore_rng(state['rng']);start_epoch=state['epoch'];history=state['history'];total_seconds=state['training_seconds']
 for epoch in range(start_epoch,200):
  hold();gen=torch.Generator().manual_seed(100000+epoch)
  loader=DataLoader(data,batch_size=128,shuffle=True,num_workers=4,pin_memory=True,drop_last=False,generator=gen,persistent_workers=False)
  net.train();loss_sum=0.;hits=0;count=0;t=time.time()
  for x,y in loader:
   hold();x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);loss,n=train_step(net,opt,scheduler,x,y);loss_sum+=loss*len(y);hits+=n;count+=len(y)
  torch.cuda.synchronize();seconds=time.time()-t;total_seconds+=seconds
  row=dict(epoch=epoch+1,examples=count,cross_entropy=loss_sum/count,training_accuracy=hits/count,lr=opt.param_groups[0]['lr'],seconds=seconds)
  assert count==len(data);history.append(row)
  state=dict(profile=name,source_fingerprint=f,epoch=epoch+1,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state(),history=history,training_seconds=total_seconds)
  save_pt(checkpoint,state);atomic(out/'progress.json',dict(stage='source_training',profile=name,epoch=epoch+1,epochs=200,source_examples=len(data),training_seconds=total_seconds,last=row,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],updated_utc=now()));print(json.dumps(row),flush=True)
 assert all(torch.isfinite(v).all() for v in net.state_dict().values())
 save_pt(out/'model.pt',{k:v.detach().cpu() for k,v in net.state_dict().items()});atomic(out/'history.json',history)
 atomic(out/'COMPLETE.json',dict(complete=True,profile=name,epochs=200,source_fingerprint=f,source_examples=len(data),source_labels_sha256=ahash(data.targets),source_seed=0,model_sha256=sha(out/'model.pt'),history_sha256=sha(out/'history.json'),training_seconds=total_seconds,checkpoint_selection='Fixed final epoch200; no target selection',iabn_source_trained=True,completed_utc=now()))
 print('SOURCE_COMPLETE',name,flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--profile',required=True);a=ap.parse_args()
 try:run(a.profile)
 except Exception as e:atomic(source_dir(a.profile)/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));raise
