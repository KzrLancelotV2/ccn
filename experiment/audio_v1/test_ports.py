"""Fast CPU mechanics checks; final task-checkpoint gates remain mandatory."""
import copy, json
from audio_v1.common import *
from audio_v1.ports import build, augment
from src.normalization import collect_moments, MomentPredictor
from src.baselines import calibrate_fisher
from src.ttn import replace_bn
from torch.utils.data import TensorDataset, DataLoader

class Toy(nn.Module):
    def __init__(self,k):
        super().__init__();self.backbone=nn.Module()
        self.backbone.spectrogram_extractor=nn.Identity();self.backbone.logmel_extractor=nn.Identity();self.backbone.fc_audioset=nn.Linear(8,527)
        self.backbone.conv=nn.Conv2d(1,8,3,padding=1);self.backbone.bn=nn.BatchNorm2d(8);self.head=nn.Linear(8,k)
    def forward(self,x):return self.head(self.backbone.bn(self.backbone.conv(x)).relu().mean((2,3)))

def run():
    torch.set_num_threads(2);seed_all(1701);result={}
    for ds in ['speech','urban']:
        k=classes(ds);x=torch.randn(k*2,1,40,64);y=torch.arange(k).repeat(2);m=Toy(k).eval()
        dl=DataLoader(TensorDataset(x,y),batch_size=16)
        moments=collect_moments(m,dl,k,'cpu');fisher=calibrate_fisher(copy.deepcopy(m),dl)
        cal={'moments':moments,'fishers':fisher,'temperature':1.25,'source_prior':torch.full((k,),1/k)}
        xx=x[:16];source=m(xx).detach();out={}
        for method in CFG['methods']:
            if method=='ttn':continue
            seed_all(7);a=build(method,ds,0,cal,model_override=copy.deepcopy(m))
            with torch.no_grad():z=a(xx);second=a(xx.flip(0))
            assert z.shape==(16,k) and torch.isfinite(z).all() and torch.isfinite(second).all(),method
            if method in ('source','balanced_bn','tribe','amaut_port'):assert torch.allclose(z,source,atol=1e-5,rtol=1e-5),(method,'readout timing')
            seed_all(7);b=build(method,ds,0,cal,model_override=copy.deepcopy(m))
            with torch.no_grad():zz=b(xx)
            assert torch.allclose(z,zz,atol=1e-5,rtol=1e-5),(method,'reset')
            out[method]='passed'
        ttn=replace_bn(copy.deepcopy(m),{'backbone.bn':torch.zeros(8)})
        assert torch.allclose(ttn(xx),source,atol=1e-5,rtol=1e-5);out['ttn_alpha_zero']='passed'
        mp=MomentPredictor(copy.deepcopy(m),moments,k);mp.configure('ccn',torch.full((k,),1/k),alpha=0)
        assert torch.allclose(mp.model(xx),source,atol=1e-5,rtol=1e-5);out['ccn_alpha_zero']='passed'
        result[ds]=out
    atomic_json(MAN/'cpu_port_tests.json',{'status':'passed','tests':result});print(json.dumps(result))

if __name__=='__main__':run()
