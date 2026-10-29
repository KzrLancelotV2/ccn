"""Small checkpoint downloaded directly to server; CPU verification only."""
import json,subprocess,urllib.request
import torch
from .common import *
from src.models import module_from_file
ASSET=ROOT/'checkpoints/cifar10_mobilenetv2_x1_0-fe6a5b48.pt'
MODULE=ROOT/'third_party/pytorch-cifar-models/pytorch_cifar_models/mobilenetv2.py'
def network():
    marker=json.loads((OUT/'model_asset.json').read_text());assert marker['sha256']==sha(ASSET)
    m=module_from_file('followup_author_mobilenetv2',MODULE)
    with torch.random.fork_rng(devices=[]):net=m.cifar10_mobilenetv2_x1_0(pretrained=False)
    net.load_state_dict(torch.load(ASSET,map_location='cpu',weights_only=True),strict=True)
    return net.eval()
def main():
    torch.set_num_threads(2);c=CFG['backbone'];assert subprocess.check_output(['git','-C',str(MODULE.parents[1]),'rev-parse','HEAD'],text=True).strip()==c['upstream_commit']
    if not ASSET.exists():
        tmp=ASSET.with_suffix('.pending');req=urllib.request.Request(c['checkpoint_url'],headers={'User-Agent':'CCN-research'})
        with urllib.request.urlopen(req,timeout=120) as r,tmp.open('wb') as f:
            while True:
                b=r.read(1024*1024)
                if not b:break
                f.write(b)
        assert sha(tmp).startswith(c['checkpoint_sha256_prefix']);tmp.replace(ASSET)
    digest=sha(ASSET);assert digest.startswith(c['checkpoint_sha256_prefix'])
    atomic(OUT/'model_asset.json',dict(path=str(ASSET),url=c['checkpoint_url'],sha256=digest,bytes=ASSET.stat().st_size,upstream_commit=c['upstream_commit'],source_sha256=sha(MODULE),verified_utc=now()))
    net=network();assert all(torch.isfinite(x).all() for x in net.state_dict().values())
    with torch.no_grad():z=net(torch.zeros(2,3,32,32));assert z.shape==(2,10) and torch.isfinite(z).all()
    atomic(OUT/'model_cpu_check.json',dict(passed=True,device='cpu',strict_load=True,parameters=sum(p.numel() for p in net.parameters()),bn_layers=sum(isinstance(m,torch.nn.BatchNorm2d) for m in net.modules()),asset_sha256=digest))
    print(json.dumps(json.loads((OUT/'model_cpu_check.json').read_text())),flush=True)
if __name__=='__main__':main()
