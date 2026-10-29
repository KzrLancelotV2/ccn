"""Small correctness/setup tests; this is not a benchmark run."""
import copy,json,time,sys,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from src.models import ROOT,vision_model,audio_model
from src.baselines import build_cifar,calibrate_fisher,official_modules
from src.normalization import MomentPredictor,collect_moments,corrected_moments,estimate_prior
torch.set_num_threads(2)
torch.manual_seed(1701)
results=[]
def check(name,fn):
    start=time.time()
    try:
        detail=fn()
        row=dict(name=name,status="passed",seconds=time.time()-start,detail=detail)
    except Exception as e:
        row=dict(name=name,status="failed",seconds=time.time()-start,error=repr(e),traceback=traceback.format_exc())
    results.append(row)
    print(json.dumps(row),flush=True)
def affine_identity():
    mp=torch.tensor([1.,4.]);vp=torch.tensor([2.,5.]);ms=torch.tensor([.5,1.]);vs=torch.tensor([3.,2.])
    a=torch.tensor([2.,.6]);b=torch.tensor([1.,-2.])
    mc,vc=corrected_moments(a*mp+b,a.square()*vp,mp,vp,ms,vs)
    torch.testing.assert_close(mc,a*ms+b);torch.testing.assert_close(vc,a.square()*vs)
    logits=torch.randn(8,10)
    p=estimate_prior(logits)
    torch.testing.assert_close(p.sum(),torch.tensor(1.))
    assert (p>0).all()
    return "Affine identity and smoothed prior normalization"
check("ccn_identities",affine_identity)
def source_checks():
    for dataset,arch,classes in [("cifar10","resnet20",10),("cifar10","resnet56",10),("cifar100","resnet20",100)]:
        m=vision_model(dataset,arch)
        with torch.no_grad():y=m(torch.rand(2,3,32,32))
        assert y.shape==(2,classes) and torch.isfinite(y).all()
    m=vision_model("imagenet","resnet50")
    with torch.no_grad():y=m(torch.rand(1,3,224,224))
    assert y.shape==(1,1000) and torch.isfinite(y).all()
    return "All four vision checkpoints strictly loaded and forwarded on CPU"
check("vision_models",source_checks)
def norm_checks():
    model=nn.Sequential(nn.Conv2d(3,4,3,padding=1),nn.BatchNorm2d(4),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(4,2)).eval()
    x=torch.randn(8,3,8,8);y=torch.arange(8)%2
    moments=collect_moments(model,DataLoader(TensorDataset(x,y),batch_size=4),2)
    with torch.no_grad():expected=model(x)
    predictor=MomentPredictor(model,moments,2)
    torch.testing.assert_close(predictor(x,"source",False),expected)
    for method in ("batch","hybrid","ccn"):
        logits=predictor(x,method,True)
        assert logits.shape==(8,2) and torch.isfinite(logits).all()
    return "Source identity, class-moment hooks, BN/Hybrid/CCN forwards"
check("moment_pipeline",norm_checks)
def baseline_checks():
    official_modules()
    x=torch.rand(8,3,32,32)
    fishers=calibrate_fisher(vision_model(),DataLoader(TensorDataset(x,torch.zeros(8,dtype=torch.long)),batch_size=4))
    methods=["source","batch_bn","balanced_bn","unmix_tns","tent","eata","tribe"]
    for method in methods:
        model=build_cifar(method,vision_model(),"cifar10",fishers=fishers,batch_size=8)
        for batch in (x,x[:3]):
            z=model(batch)
            assert z.shape==(len(batch),10) and torch.isfinite(z).all(),method
        print("BASELINE_FORWARD_OK",method,flush=True)
    return "Seven native baseline adapters; full and tail batches (synthetic Fisher is smoke-only)"
check("native_baselines",baseline_checks)
def cuda_check():
    assert torch.cuda.is_available()
    # Tiny allocation/kernel only; no training, avoid all four busy GPUs.
    x=torch.tensor([1.,2.],device="cuda:0")
    torch.testing.assert_close((x+x).cpu(),torch.tensor([2.,4.]))
    return {"devices":torch.cuda.device_count(),"first":torch.cuda.get_device_name(0)}
check("cuda_runtime",cuda_check)
report={"torch":torch.__version__,"results":results,"all_passed":all(r["status"]=="passed" for r in results)}
(ROOT/"manifests/smoke.json").write_text(json.dumps(report,indent=2))
raise SystemExit(0 if report["all_passed"] else 1)
