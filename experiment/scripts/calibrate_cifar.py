"""Rebuild source statistics on the remote server; no test data."""
import argparse,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader,Subset
from src.models import ROOT,vision_model
from src.data import cifar,calibration_subset
from src.normalization import collect_moments
from src.baselines import calibrate_fisher
parser = argparse.ArgumentParser()
parser.add_argument("--dataset",choices=["cifar10","cifar100"],required=True)
parser.add_argument("--architecture",choices=["resnet20","resnet56"],default="resnet20")
parser.add_argument("--device",default="cpu")
parser.add_argument("--threads",type=int,default=4)
args = parser.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(1701)
start = time.time()
name = args.dataset+"_"+args.architecture
source = cifar(args.dataset,True)
subset,ids = calibration_subset(source)
classes = len(source.classes)
loader = DataLoader(subset,batch_size=128,shuffle=False)
moments = collect_moments(vision_model(args.dataset,args.architecture,args.device),loader,classes,args.device)
out = ROOT/"checkpoints/calibration"
out.mkdir(exist_ok=True)
torch.save({"moments":moments,"indices":ids.tolist(),"dataset":args.dataset,"architecture":args.architecture,
            "partition":"train","per_class":200,"seed":1701},out/(name+"_moments.pt"))
# Same 2000-image Fisher budget from the class-moment pool.
fisher_ids = ids[:2000]
fisher_loader = DataLoader(Subset(source,fisher_ids.tolist()),batch_size=64,shuffle=False)
fishers = calibrate_fisher(vision_model(args.dataset,args.architecture,args.device),fisher_loader)
torch.save({"fishers":{n:[t.cpu() for t in pair] for n,pair in fishers.items()},
            "indices":fisher_ids.tolist(),"partition":"train"},out/(name+"_fisher.pt"))
(ROOT/"manifests"/("calibration_"+name+".json")).write_text(json.dumps(
    {"status":"ready","dataset":args.dataset,"architecture":args.architecture,"partition":"train",
     "moment_samples":len(ids),"fisher_samples":len(fisher_ids),"seconds":time.time()-start,
     "note":"Fresh Linux calibration; not numerically audited against historical Windows artifacts"},indent=2))
print("CALIBRATION_READY",name,time.time()-start,flush=True)
