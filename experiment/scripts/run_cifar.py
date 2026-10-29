"""One explicit condition; no implicit all-dataset sweep or hyperparameter search."""
import argparse,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import numpy as np
import torch
from src.models import ROOT,vision_model
from src.data import require_asset,cifar,cifar_heldout_ids
from src.normalization import MomentPredictor,output_em
from src.baselines import build_cifar
p=argparse.ArgumentParser()
p.add_argument("--dataset",choices=["cifar10","cifar100"],required=True)
p.add_argument("--architecture",choices=["resnet20","resnet56"],default="resnet20")
p.add_argument("--method",choices=["source","batch_bn","hybrid_ttn","ccn","balanced_bn","unmix_tns","tent","eata","tribe"],required=True)
p.add_argument("--corruption",required=True)
p.add_argument("--severity",type=int,choices=range(1,6),default=1)
p.add_argument("--order",choices=["shuffled","class_sorted"],default="shuffled")
p.add_argument("--seed",type=int,default=101)
p.add_argument("--batch-size",type=int,default=64)
p.add_argument("--device",default="cpu")
p.add_argument("--threads",type=int,default=4)
p.add_argument("--smoke-samples",type=int,default=0,help="Truncated diagnostic, never a complete condition")
args=p.parse_args()
torch.set_num_threads(args.threads);torch.manual_seed(args.seed);np.random.seed(args.seed)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
model=vision_model(args.dataset,args.architecture,args.device)
name=args.dataset+"_"+args.architecture
cal=ROOT/"checkpoints/calibration"
if args.method in ("hybrid_ttn","ccn"):
    payload=torch.load(cal/(name+"_moments.pt"),map_location="cpu",weights_only=True)
    predictor=MomentPredictor(model,payload["moments"],10 if args.dataset=="cifar10" else 100)
elif args.method=="eata":
    payload=torch.load(cal/(name+"_fisher.pt"),map_location=args.device,weights_only=True)
    predictor=build_cifar(args.method,model,args.dataset,payload["fishers"],args.batch_size)
else:
    predictor=build_cifar(args.method,model,args.dataset,batch_size=args.batch_size)
clean=cifar(args.dataset,False)
labels=np.asarray(clean.targets)
if args.corruption=="clean":
    images=clean.data
else:
    require_asset(args.dataset+"c")
    folder=ROOT/"data"/(args.dataset+"c")/("CIFAR-10-C" if args.dataset=="cifar10" else "CIFAR-100-C")
    path=folder/(args.corruption+".npy")
    if path.parent.resolve()!=folder.resolve():raise ValueError("Invalid corruption name")
    full=np.load(path,mmap_mode="r",allow_pickle=False)
    if full.shape!=(50000,32,32,3):raise ValueError("Unexpected corruption array")
    images=full[(args.severity-1)*10000:args.severity*10000]
    cy=np.load(folder/"labels.npy",allow_pickle=False)
    cy=cy[(args.severity-1)*10000:args.severity*10000] if len(cy)==50000 else cy
    if not np.array_equal(labels,cy):raise ValueError("Corruption identity/label mismatch")
_,ids=cifar_heldout_ids(labels)
rng=np.random.default_rng(args.seed);ids=rng.permutation(ids)
if args.order=="class_sorted":ids=ids[np.argsort(labels[ids],kind="stable")]
if args.smoke_samples:ids=ids[:args.smoke_samples]
native,em=[],[]
start=time.time()
for lo in range(0,len(ids),args.batch_size):
    batch=ids[lo:lo+args.batch_size]
    x=torch.from_numpy(np.array(images[batch],copy=True)).permute(0,3,1,2).float().div_(255).to(args.device)
    if args.method in ("hybrid_ttn","ccn"):
        logits=predictor(x,"hybrid" if args.method=="hybrid_ttn" else "ccn",False)
    else:
        with torch.no_grad():logits=predictor(x)
    logits=logits.detach()
    if not torch.isfinite(logits).all():raise ValueError("Nonfinite predictions")
    native.extend(logits.argmax(-1).cpu().tolist())
    em.extend(output_em(logits).argmax(-1).cpu().tolist())
if args.device.startswith("cuda"):torch.cuda.synchronize()
seconds=time.time()-start
key="_".join(str(v) for v in [name,args.method,args.corruption,args.severity,args.order,args.seed,args.batch_size])
if args.smoke_samples:key+="_SMOKE"
folder=ROOT/"results"/key
folder.mkdir(exist_ok=False)
np.savez_compressed(folder/"predictions.npz",indices=ids,labels=labels[ids],native=np.asarray(native),em=np.asarray(em))
result=dict(config=vars(args),samples=len(ids),complete_condition=not bool(args.smoke_samples),
            native_accuracy=float(np.mean(np.asarray(native)==labels[ids])),
            em_accuracy=float(np.mean(np.asarray(em)==labels[ids])),seconds=seconds,
            note="Fresh Linux execution; setup runner is not the frozen paper matrix")
(folder/"summary.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
