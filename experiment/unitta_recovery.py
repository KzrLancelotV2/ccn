"""Explicit numerical-recovery overlay; frozen upstream campaign stays immutable.
Original valid BDN updates are bitwise unchanged. Invalid updates are retried
with the group momentum cap already used by official BalancedBN v5. If the
retry remains invalid (inherited invalid local moments), reject that layer's
statistics update and keep its previous valid domain moments. No output clamp.
"""
import sys,json,os,subprocess,runpy
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
EVENTS=[]
def install():
 from unitta_v1.adapters import author
 _,bdn=author(False)
 original=bdn.update_statistics_BDN_2d
 if getattr(original,'numerical_guard',False):return
 def guarded(lm,lv,dm,dv,m,data,label,domain,nc,nd):
  old=[x.clone() for x in (lm,lv,dm,dv)]
  original(lm,lv,dm,dv,m,data,label,domain,nc,nd)
  def valid():return bool(torch.isfinite(dm).all() and torch.isfinite(dv).all() and (dv>=0).all() and torch.isfinite(lm).all() and torch.isfinite(lv).all())
  if valid():return
  evidence=dict(original_domain_var_min=float(dv.min()),momentum=m)
  for dst,src in zip((lm,lv,dm,dv),old):dst.copy_(src)
  groups,inverse,counts=torch.unique(domain*nc+label,return_inverse=True,return_counts=True)
  w=torch.minimum(torch.full_like(counts,m,dtype=data.dtype),1/counts.to(data.dtype)).unsqueeze(1)
  delta=data-lm[domain*nc+label,:,None,None]
  ix=inverse[:,None].expand(-1,data.shape[1])
  shift=torch.zeros((len(groups),data.shape[1]),device=data.device,dtype=data.dtype)
  shift.scatter_add_(0,ix,delta.mean((2,3)));shift*=w
  change=torch.zeros_like(shift)
  change.scatter_add_(0,ix,delta.square().mean((2,3))-lv[domain*nc+label]);change*=w
  lm[groups]+=shift;lv[groups]+=change-shift.square()
  dm.copy_(lm.reshape(nd,nc,-1).mean(1))
  dv.copy_(lv.reshape(nd,nc,-1).mean(1)+lm.reshape(nd,nc,-1).var(1))
  evidence.update(max_group_count=int(counts.max()),action='capped_group_retry')
  if not valid():
   for dst,src in zip((lm,lv,dm,dv),old):dst.copy_(src)
   assert valid(),'Pre-update domain state was already invalid'
   evidence['action']='reject_invalid_layer_update'
  EVENTS.append(evidence)
 guarded.numerical_guard=True
 bdn.update_statistics_BDN_2d=guarded
 return original,guarded

def main():
 module=sys.argv[1];sys.argv=sys.argv[1:]
 from unitta_v1 import common as c
 manifest=c.OUT/'NUMERICAL_RECOVERY.json'
 receipt=json.loads(manifest.read_text())
 assert c.sha(Path(__file__))==receipt['code_sha256']
 c.identity()
 install()
 atomic=c.atomic
 def annotated(path,data):
  name=Path(path).name
  if isinstance(data,dict) and (name in ['summary.json','aggregate.json','COMPLETE.json'] or 'timing' in str(path)):
   data=dict(data,numerical_recovery=dict(manifest_sha256=c.sha(manifest),code_sha256=receipt['code_sha256'],events=list(EVENTS)))
   if name=='COMPLETE.json' and 'files' in data:data['files']=dict(data['files'],**{'NUMERICAL_RECOVERY.json':c.sha(manifest)})
  atomic(path,data)
  if name=='summary.json':EVENTS.clear()
 c.atomic=annotated
 if module=='unitta_v1.queue':
  import unitta_v1.queue as q
  def launch(mod,args,gpu,label):
   log=(c.LOG/(label+'.log')).open('a')
   p=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),mod,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
   return p,log
  q.launch=launch;q.main()
 else:
  runpy.run_module(module,run_name='__main__')
  if module=='unitta_v1.report':
   p=c.OUT/'REPORT.md';s=p.read_text();s=s.replace('UniTTA is the complete official BDN + COFA method.','UniTTA uses official BDN + COFA with an explicitly recorded invalid-variance recovery guard; it is not an unchanged-code reproduction.')
   p.write_text(s+'\nNumerical recovery: valid upstream updates are unchanged. Invalid BDN updates are retried with capped group momentum, then rejected if still invalid. Previously completed finite conditions are retained unchanged. See NUMERICAL_RECOVERY.json and per-condition event records.\n')
if __name__=='__main__':main()
