"""Numerical parity with the unchanged, SHA256-verified local research code.
Synthetic class moments exercise inference equations; this is not a data/result replay.
"""
import sys,copy,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R))
sys.path.insert(0,str(R/"reference/local_study/outputs/research"))
import torch
import core as reference
from src.models import vision_model,ROOT,NORMALIZATION
from src.normalization import MomentPredictor
torch.set_num_threads(2)
torch.manual_seed(1701)
rows=[]
for dataset,arch,classes in [("cifar10","resnet20",10),("cifar100","resnet20",100),("cifar10","resnet56",10)]:
    wrapped=vision_model(dataset,arch)
    backbone=getattr(reference.resnet,dataset+"_"+arch)(pretrained=False).eval()
    backbone.load_state_dict(wrapped.network.state_dict(),strict=True)
    original={}
    for name,bn in backbone.named_modules():
        if isinstance(bn,torch.nn.BatchNorm2d):
            mean=bn.running_mean[None]+torch.randn(classes,bn.num_features)*.1
            var=bn.running_var[None]*(.8+.4*torch.rand(classes,bn.num_features))
            original[name]={"mean":mean,"second":mean.square()+var}
    old=reference.Predictor(backbone,original)
    fresh=MomentPredictor(wrapped,{"network."+n:v for n,v in original.items()},classes)
    mean,std=NORMALIZATION[dataset]
    configs=[
        ("source",{"kind":"source"}),
        ("batch",{"kind":"batch"}),
        ("hybrid",{"kind":"hybrid"}),
        ("ccn",{"kind":"ccn","first_pass":"hybrid","prior":"source_em","alpha":.5})]
    for batch in (8,3):
        raw=torch.rand(batch,3,32,32)
        normalized=(raw-raw.new_tensor(mean)[None,:,None,None])/raw.new_tensor(std)[None,:,None,None]
        for method,cfg in configs:
            with torch.no_grad():
                expected=old.predict(normalized,batch,cfg)
                actual=fresh(raw,method,False)
            error=(expected-actual).abs().max().item()
            torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-5)
            old_em=expected+reference.estimate_prior(expected,batch,"em")[0].clamp_min(1e-8).log()
            corrected=fresh(raw,method,True)
            # The new general-prior API subtracts log(source_prior), a class-constant
            # in CIFAR. Compare probabilities, not logits differing by that constant.
            torch.testing.assert_close(corrected.softmax(-1),old_em.softmax(-1),atol=2e-5,rtol=2e-5)
            rows.append(dict(dataset=dataset,architecture=arch,batch=batch,method=method,max_logit_error=error))
result={"passed":True,"cases":rows,"scope":"CPU inference equations, synthetic moments; not full native stream replay","torch":torch.__version__}
(R/"manifests/local_code_parity.json").write_text(json.dumps(result,indent=2))
print("LOCAL_CODE_PARITY_PASSED",len(rows),"max_error",max(r["max_logit_error"] for r in rows))
