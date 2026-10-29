"""Frozen 30-epoch TTN source fitting; checkpoint each epoch for safe resume."""
import json,time,copy
from types import SimpleNamespace as NS
from torch.utils.data import Dataset,Subset
from torchvision import transforms as T
from src.baselines import official_modules
from src.models import module_from_file
from src.ttn import obtain_prior,replace_bn,regularizer,TTNBatchNorm
from .common import *

class Augmented(Dataset):
    def __init__(self,base):
        self.base=base;official_modules()
        mod=module_from_file('official_tribe.utils.custom_transforms',ROOT/'third_party/TRIBE/core/utils/custom_transforms.py')
        transform=mod.get_tta_transforms(NS(INPUT=NS(SIZE=(64,64))))
        self.transform=T.Compose([t for t in transform.transforms if t.__class__.__name__!='GaussianNoise'])
    def __len__(self):return len(self.base)
    def __getitem__(self,i):
        x,y=self.base[i];return self.transform(x),y

def main():
    setup();frozen()
    if (CAL/'ttn.pt').exists():source_load('ttn');return
    data=source_data();net=model();start=time.time();prior_ids=np.random.default_rng(1701).permutation(len(data))[:1024]
    if (CAL/'ttn_prior.pt').exists():prior=source_load('ttn_prior')['prior']
    else:
        stage('ttn_source_prior',images=1024);prior=obtain_prior(net,loader(data,prior_ids,batch_size=32),'cuda:0')
        prior={k:v.cpu() for k,v in prior.items()};source_save('ttn_prior',prior=prior,indices=prior_ids.tolist())
    replace_bn(net,prior);unchanged={n:v.cpu().clone() for n,v in net.state_dict().items() if not n.endswith('.alpha')}
    params=[m.alpha for m in net.modules() if isinstance(m,TTNBatchNorm)];opt=torch.optim.Adam(params,lr=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=30);resume=CAL/'ttn_resume.pt';progress=[];first=0
    if resume.exists():
        state=torch.load(resume,map_location='cuda:0',weights_only=True);assert state['protocol_sha256']==protocol_sha()
        net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);progress=state['progress'];first=state['epoch']
    for epoch in range(first,30):
        # Per-epoch seeds make an epoch restart exact, including worker augmentations.
        seed(1701+epoch);ids=np.random.default_rng(1701+epoch).permutation(len(data))
        ce_sum=mse_sum=0.;batches=0
        for x,y in loader(Augmented(Subset(data,ids.tolist())),batch_size=200,workers=4):
            opt.zero_grad(set_to_none=True);ce=F.cross_entropy(net(x.cuda()),y.cuda());mse=regularizer(net);loss=ce+mse
            assert torch.isfinite(loss);loss.backward();opt.step()
            with torch.no_grad():
                for a in params:a.clamp_(0,1)
            ce_sum+=float(ce.detach());mse_sum+=float(mse.detach());batches+=1
        scheduler.step()
        for n,v in net.state_dict().items():
            if not n.endswith('.alpha'):assert torch.equal(v.cpu(),unchanged[n]),n
        row=dict(epoch=epoch+1,ce=ce_sum/batches,mse=mse_sum/batches,seconds_this_process=time.time()-start);progress.append(row)
        save_pt(resume,dict(protocol_sha256=protocol_sha(),epoch=epoch+1,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),progress=progress))
        stage('ttn_source_training',**row)
    alpha={n:m.alpha.detach().cpu() for n,m in net.named_modules() if isinstance(m,TTNBatchNorm)}
    source_save('ttn',prior=prior,alpha=alpha,epochs=30,progress=progress,prior_indices=prior_ids.tolist(),source_examples=100000,seed=1701,per_epoch_seed='1701+epoch',frozen_backbone_verified=True)
    atomic(CAL/'ttn_manifest.json',dict(complete=True,sha256=sha(CAL/'ttn.pt'),protocol_sha256=protocol_sha(),completed_utc=now(),epochs=30))
    stage('ttn_source_complete')

if __name__=='__main__':main()
