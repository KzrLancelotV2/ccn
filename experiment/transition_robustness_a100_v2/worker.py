import argparse,gc,sys,random
import torch
from .common import *
# The pinned original factory is used only for full-clean port validation.
sys.path.insert(0,str(ROOT/'reference/native_migration/outputs/research'))
import core
from gradient_reference import native
from transition_robustness_v1 import runner as runner

def rng():return (torch.random.get_rng_state(),torch.cuda.get_rng_state(),np.random.get_state(),random.getstate())
def set_rng(s):
 torch.random.set_rng_state(s[0]);torch.cuda.set_rng_state(s[1]);np.random.set_state(s[2]);random.setstate(s[3])
def compare(actual,reference):
 a=list(actual.state_dict().values());b=list(reference.state_dict().values());assert len(a)==len(b)
 for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
 assert runner.digest_tree(actual.optimizer.state_dict())==runner.digest_tree(reference.optimizer.state_dict())
 for name in ['current_model_probs','num_samples_update_1','num_samples_update_2']:
  if hasattr(actual,name):assert runner.digest_tree(getattr(actual,name))==runner.digest_tree(getattr(reference,name))

def prepare(j,c,identity):
 d=reference_dir(j,c)
 if (d/'summary.json').exists():return verify_reference(j,c,identity)
 hold();a,_=old.control(j['dataset'],c,j['regime'],j['seed']);x,y=core.corrupt_data(j['dataset'],c,0 if c=='clean' else 5)
 np.testing.assert_array_equal(y[a['indices']],a['labels'])
 p=runner.Pipeline(j['dataset'],j['group'],j['seed']);original=None
 if c=='clean':
  start=rng();original=native('tent_adam' if j['group']=='tent' else j['group'],j['dataset'],'resnet20');compare(p.model,original);set_rng(start)
 preds=[]
 for at in range(0,9000,64):
  pixels=x[a['indices'][at:at+64]];v=runner.raw_images(pixels)
  before=rng()
  with torch.no_grad():z=p.model(v).detach()
  after=rng()
  if original is not None:
   set_rng(before)
   with torch.no_grad():expected=original(v).detach()
   torch.testing.assert_close(z,expected,rtol=0,atol=0);compare(p.model,original)
   assert runner.digest_tree(torch.random.get_rng_state())==runner.digest_tree(after[0])
   assert runner.digest_tree(torch.cuda.get_rng_state())==runner.digest_tree(after[1])
   set_rng(after)
  assert torch.isfinite(z).all();preds.append(z.argmax(-1).cpu().numpy().astype(np.int16))
 pred=np.concatenate(preds);save(d/'predictions.npz',predictions=pred,indices=a['indices'],labels=a['labels'])
 atomic(d/'summary.json',dict(complete=True,case=j,corruption=c,fingerprint=identity,physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),raw_sha256=sha(d/'predictions.npz'),accuracy=float(np.mean(pred==a['labels'])),historical_accuracy=float(np.mean(a[j['group']]==a['labels'])),historical_disagreements=int(np.sum(pred!=a[j['group']])),original_port_exact=(c=='clean'),environment=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name()),completed_utc=now()))
 del p,original;gc.collect();torch.cuda.empty_cache()
 print('RESET_REFERENCE',case_key(j),c,'complete',flush=True);return verify_reference(j,c,identity)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--assignments',required=True);args=ap.parse_args()
 runner.setup();torch.use_deterministic_algorithms(True);identity=fingerprint();assigned=json.loads(Path(args.assignments).read_text());gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
 runner.verify=verify
 for j in assigned['residual_jobs']:
  runner.control=lambda d,c,r,s: control(d,c,r,s,methods=['unmix_tns'])
  runner.run(j,identity)
 for case in assigned['cases']:
  assert lock()['owners'][case_key(case)]==gpu
  for c in ['clean']+CFG['corruptions']:prepare(case,c,identity)
  runner.control=lambda d,c,r,s,method=case['group']:control(d,c,r,s,methods=[method])
  for direction in CFG['directions']:
   j=dict(case,direction=direction);runner.run(j,identity)
 print('WORKER_COMPLETE',gpu,flush=True)
if __name__=='__main__':main()
