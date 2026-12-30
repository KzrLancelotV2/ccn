"""CPU instrumented, source-BN feature transfer test; labels used for diagnosis."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import csv, hashlib, json, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]; SRC=ROOT/"outputs/research"; sys.path.insert(0,str(SRC))
from core import clean_data, corrupt_data, partitions, tensor_images, estimate_prior, prototype_path, sha256, DOWNLOADS
from vendor import resnet
import balanced_warmup as bw
P=json.loads((HERE/"protocol.json").read_text())
OUT=SRC/"results/ccn_revision_v2/mechanism"
TEMP=json.loads((ROOT/"work/adopted_ccn_package/config.json").read_text())["warmup_temperatures"]

def write_csv(path,rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(path)

def backbone(ds,arch):
    n=getattr(resnet,ds+"_"+arch)(pretrained=False)
    n.load_state_dict(torch.load(DOWNLOADS/(ds+"_"+arch+".pt"),map_location="cpu",weights_only=True))
    return n.eval().requires_grad_(False)

def collect(net,layers,x,ids,ds):
    output={name:[] for name in layers}
    def hook(name):
        def capture(_,args):
            h=args[0].detach().double();output[name].append(torch.stack([h.mean((2,3)),h.square().mean((2,3))],1).numpy())
        return capture
    handles=[net.get_submodule(n).register_forward_pre_hook(hook(n)) for n in layers]
    try:
        for start in range(0,len(ids),128):
            net(tensor_images(x[ids[start:start+128]],ds,"cpu"))
    finally:
        for h in handles:h.remove()
    return {n:np.concatenate(v) for n,v in output.items()}

def moments(x):
    m,q=np.moveaxis(x,-2,0)
    return m,np.sqrt(np.maximum(q-m*m,1e-8))

@torch.inference_mode()
def run():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    paths=[HERE/"protocol.json",Path(__file__),SRC/"core.py",SRC/"balanced_warmup.py",ROOT/"work/adopted_ccn_package/config.json",*__import__('extra_baselines').OFFICIAL_FILES]
    for ds in P["mechanism"]["datasets"]: paths.extend([prototype_path(ds,"resnet20"),DOWNLOADS/(ds+"_resnet20.pt")])
    frozen={str(p.relative_to(ROOT)):sha256(p) for p in paths}
    receipt=OUT/"FROZEN.json"
    if receipt.exists(): assert json.loads(receipt.read_text())==frozen
    else: receipt.write_text(json.dumps(frozen,indent=2))
    for ds in P["mechanism"]["datasets"]:
        xc,y=clean_data(ds);_,base=partitions(y);K=int(y.max())+1
        net=backbone(ds,"resnet20");names=[n for n,m in net.named_modules() if isinstance(m,nn.BatchNorm2d)]
        layers=[names[0],names[len(names)//2],names[-1]]
        source=torch.load(prototype_path(ds,"resnet20"),map_location="cpu",weights_only=True)
        assert source["checkpoint_sha256"]==sha256(DOWNLOADS/(ds+"_resnet20.pt"))
        with patch.object(bw,"load_backbone",backbone): warm=bw.BalancedWarmup(ds,"resnet20")
        clean=collect(net,layers,xc,base,ds); inverse=np.full(len(y),-1);inverse[base]=np.arange(len(base))
        for corruption in P["corruptions"]:
            dest=OUT/(ds+"__"+corruption);dest.mkdir(exist_ok=True)
            if (dest/"COMPLETE.json").exists():
                for n,h in json.loads((dest/"COMPLETE.json").read_text()).items():assert sha256(dest/n)==h
                continue
            xt,yt=corrupt_data(ds,corruption,5);assert np.array_equal(y,yt)
            target=collect(net,layers,xt,base,ds);scores=[];examples=[]
            for fold in P["mechanism"]["fold_seeds"]:
                rng=np.random.default_rng(fold);cls=rng.permutation(K)
                pools={c:rng.choice(base[y[base]==c],64,replace=False) for c in range(K)}
                for side in range(2):
                    fit,test=(cls[:K//2],cls[K//2:])[::1 if side==0 else -1]
                    assert not set(fit)&set(test)
                    warm.reset()
                    for j,c in enumerate(fit):
                        ids=np.r_[pools[c][:48],pools[fit[(j+1)%len(fit)]][48:]]
                        x=tensor_images(xt[ids],ds,"cpu");w=warm.predict(x)
                        est=estimate_prior(w/TEMP[ds+"_resnet20"],64,"em")[0].numpy().astype(float);warm.update(x,w)
                        oracle=np.bincount(y[ids],minlength=K)/64
                        for layer in layers:
                            s=source["stats"][layer];pmean=s['mean'].double().numpy();psec=s['second'].double().numpy()
                            mod=net.get_submodule(layer);den=mod.running_var.double().clamp_min(1e-8).sqrt().numpy()
                            t,st=moments(target[layer][inverse[ids]].mean(0))
                            clean_ref,sc=moments(np.stack([clean[layer][inverse[pools[d]]].mean(0) for d in test]))
                            actual,sa=moments(np.stack([target[layer][inverse[pools[d]]].mean(0) for d in test]))
                            for branch,prior in [("unchanged",None),("estimated",est),("oracle",oracle)]:
                                if prior is None: mu,sd=clean_ref,sc
                                else:
                                    ref=prior@pmean; scale=st/np.sqrt(np.maximum(prior@psec-ref**2,1e-8))
                                    mu=t+scale*(clean_ref-ref);sd=scale*sc
                                scores.append(dict(dataset=ds,corruption=corruption,fold=fold,direction=side,anchor=int(c),layer=layer,method=branch,mean_error=float((abs(mu-actual)/den).mean()),sd_error=float((abs(sd-sa)/den).mean())))
                                if branch=="estimated" and layer==layers[0]:
                                    orig=mod.running_mean.numpy();cl=clean[layer][inverse[ids],0].mean(0)
                                    for k in range(len(ref)):
                                        examples.append(dict(dataset=ds,corruption=corruption,fold=fold,direction=side,anchor=int(c),layer=layer,channel=k,source=orig[k],matched=ref[k],clean=cl[k],corrupted=t[k],source_sd=den[k],gain=(abs(orig[k]-cl[k])-abs(ref[k]-cl[k]))/den[k]))
            write_csv(dest/"scores.csv",scores);write_csv(dest/"examples.csv",examples)
            (dest/"COMPLETE.json").write_text(json.dumps({n:sha256(dest/n) for n in ["scores.csv","examples.csv"]}))
            print(ds,corruption,len(scores),flush=True)
    (OUT/"COMPLETE.json").write_text(json.dumps({"jobs":30,"frozen":sha256(receipt),"receipts":{d.name:sha256(d/"COMPLETE.json") for d in OUT.iterdir() if d.is_dir()}}))

if __name__=="__main__":run()
