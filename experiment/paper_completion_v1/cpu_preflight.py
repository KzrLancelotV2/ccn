"""Real frozen source-model checks on CPU before queuing any new GPU inference."""
import gc
import torch
from .common import *
from .components import patch,choose

def main():
 setup();core=install();rows=[]
 for ds in CFG['datasets']:
  proto=torch.load(core.prototype_path(ds,'resnet20'),map_location='cpu',weights_only=True);checkpoint=core.DOWNLOADS/f'{ds}_resnet20.pt';assert sha(checkpoint)==proto['checkpoint_sha256']
  net=getattr(core.resnet,ds+'_resnet20')(pretrained=False);net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True);net.eval().requires_grad_(False);p=core.Predictor(net,proto['stats']);x,y=core.clean_data(ds,True);ids=np.asarray(proto['train_indices']);subsets=select_subsets(ids,y);assert len(subsets)==9
  im=core.tensor_images(x[ids[:104]],ds,device='cpu');panels=[]
  with torch.no_grad():
   for lo,hi in [(0,64),(64,104)]:
    xx=im[lo:hi];q=xx.new_full((1,p.nclass),1/p.nclass)
    if hasattr(p.layers[0],'component'):choose(p,'full')
    p.configure('ccn',len(xx),q,alpha=.5);before=p.model(xx).clone()
    if not hasattr(p.layers[0],'component'):patch(p)
    choose(p,'full');assert torch.equal(before,p.model(xx))
    zs={}
    for component in CFG['decomposition']['variants']:
     choose(p,component);zs[component]=p.model(xx).clone();assert torch.isfinite(zs[component]).all()
    for component in reversed(CFG['decomposition']['variants']):choose(p,component);assert torch.equal(zs[component],p.model(xx))
    p.configure('source',len(xx));source=p.model(xx).clone()
    for component in ['full']+CFG['decomposition']['variants']:
     choose(p,component);p.configure('ccn',len(xx),q,alpha=0);torch.testing.assert_close(p.model(xx),source,rtol=2e-5,atol=2e-5)
    panels.append(dict(batch_size=len(xx),full_exact=True,branch_order_independent=True,alpha_zero_matches_source=True,finite=True))
  for reg in CFG['regimes']:
   j=dict(phase='decomposition',dataset=ds,corruption='gaussian_noise',regime=reg,seed=101);ci,cy,q,rr,meta=saved(j);assert len(ci)==len(cy)==9000 and q.shape==(141,p.nclass);np.testing.assert_allclose(q.sum(1),1,atol=2e-6)
   from .mixed import controls,materialize
   for group in ['ccn_bundle','source','batch_bn','ttn','hybrid_ttn','unmix_tns','tent','eata','tribe']:
    mj=dict(phase='mixed',dataset=ds,regime=reg,seed=101,group=group);mi,my,mm,_=controls(mj);assert np.array_equal(mi,ci) and np.array_equal(my,cy)
   # Data assembly only: no target-model forward in this preflight.
   pixels=materialize(ds,ci,cy,assignment(9000,101));assert pixels.shape==(9000,32,32,3) and pixels.dtype==np.uint8
  rows.append(dict(dataset=ds,source_only_model_forwards=True,source_checkpoint_sha256=sha(checkpoint),source_pool_sha256=ahash(ids),source_pool=len(ids),nested_subsets=9,panels=panels,saved_control_alignment=True,target_pixel_assembly=True));print(ds,'CPU_PREFLIGHT_PASSED',flush=True)
  del p,net,im,x;gc.collect()
 atomic(OUT/'CPU_PREFLIGHT.json',dict(passed=True,protocol_sha256=sha(PKG/'protocol.json'),rows=rows,completed_utc=now()))

if __name__=='__main__':main()
