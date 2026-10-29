"""Load pretrained audio backbone and test fresh task heads; no trained-task accuracy."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.models import ROOT,audio_model,module_from_file
torch.set_num_threads(2)
torch.manual_seed(1701)
rows=[]
for classes in (35,10):
    model=audio_model(classes)
    with torch.no_grad():out=model(torch.randn(2,32000)*.01)
    assert out.shape==(2,classes) and torch.isfinite(out).all()
    rows.append({"classes":classes,"status":"passed","head":"random_requires_source_training"})
    del model
# Smoke the authors' actual entropy/consistency functions, not a differently defined MSE.
from types import SimpleNamespace
loss=module_from_file("author_dhauds_loss",ROOT/"third_party/DHAuDS/lib/loss.py")
a=torch.randn(4,10,requires_grad=True);b=torch.randn(4,10,requires_grad=True)
args=SimpleNamespace(ent_rate=1.,mse_rate=1.,device="cpu")
value=loss.entropy(args,a)+loss.entropy(args,b)+loss.mse(args,a,b)
value.backward()
assert torch.isfinite(value) and torch.isfinite(a.grad).all()
(ROOT/"manifests/audio_smoke.json").write_text(json.dumps({"models":rows,"dhauds_loss":"passed","port_validated":False},indent=2))
print("AUDIO_BACKBONE_AND_LOSS_SMOKE_PASSED")
