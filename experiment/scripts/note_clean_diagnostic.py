"""Post-hoc CPU diagnostic: isolate IABN insertion from online adaptation.
Not a new tuned variant; all original NOTE settings/results are preserved.
"""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from note_cifar10_v1.common import *
from note_cifar10_v1.port import iabn
from src.models import vision_model
from src.data import cifar,cifar_heldout_ids

setup();seed_all(1701);identity()
p=OUT/'clean_insertion_diagnostic'
if (p/'COMPLETE.json').exists():
 r=json.loads((p/'COMPLETE.json').read_text());assert sha(p/'predictions.npz')==r['raw_sha256'];print(json.dumps(r));raise SystemExit
p.mkdir(parents=True,exist_ok=True)
atomic(p/'PLAN.json',dict(purpose='Post-hoc diagnosis after observing clean online NOTE accuracy around84%; quantify unadapted IABN insertion on the same source checkpoint.',device='cpu',selection='All9000 existing clean heldout identities; no target tuning, no parameter changes, no benchmark reruns.',created_utc=now()))
data=cifar('cifar10',False);y=np.asarray(data.targets);ids=cifar_heldout_ids(y)[1]
net=iabn.convert_iabn(vision_model('cifar10','resnet20','cpu')).eval()
before={k:v.detach().clone() for k,v in net.state_dict().items()};parts=[];start=time.time()
with torch.no_grad():
 for i in range(0,len(ids),64):
  x=torch.from_numpy(data.data[ids[i:i+64]].copy()).permute(0,3,1,2).float()/255
  parts.append(net(x))
assert all(torch.equal(v,net.state_dict()[k]) for k,v in before.items())
z=torch.cat(parts).numpy();pred=z.argmax(1)
np.savez_compressed(p/'predictions.npz',logits=z,predictions=pred,labels=y[ids],indices=ids)
r=dict(complete=True,diagnostic_only=True,post_hoc=True,device='CPU',samples=len(ids),metrics=metrics(pred,y[ids]),unchanged_model_state=True,seconds=time.time()-start,stream_sha256=ahash(ids),labels_sha256=ahash(y[ids]),raw_sha256=sha(p/'predictions.npz'),script_sha256=sha(Path(__file__)),completed_utc=now())
atomic(p/'COMPLETE.json',r);print(json.dumps(r),flush=True)
