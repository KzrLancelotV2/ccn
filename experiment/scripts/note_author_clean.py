"""Validate the released IABN-trained ResNet18 on the clean heldout CIFAR split.
Separate source-recipe diagnostic, never a matched-ResNet20 benchmark row.
"""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from note_cifar10_v1.common import *
from note_cifar10_v1.port import load,iabn
from src.data import cifar,cifar_heldout_ids

setup();seed_all(1701);identity();p=OUT/'author_source_clean_diagnostic'
if (p/'COMPLETE.json').exists():
 r=json.loads((p/'COMPLETE.json').read_text());assert sha(p/'predictions.npz')==r['raw_sha256'];print(json.dumps(r));raise SystemExit
base=ROOT/'checkpoints/note_author_cifar10'
download=json.loads((base/'DOWNLOAD.json').read_text());assert download['zip_crc_passed']
cp=base/'cifar10/Src/tgt_test/reproduce_src_0_iabn_k4/cp/cp_last.pth.tar'
p.mkdir(parents=True,exist_ok=True)
atomic(p/'PLAN.json',dict(purpose='Check official released IABN-trained source model after diagnosing clean degradation in the shared-checkpoint port.',source_seed=0,checkpoint_sha256=sha(cp),checkpoint_source=download['source'],archive_sha256=download['sha256'],device='cpu',scope='All9000 existing clean heldout identities. No adaptation or parameter selection. Different architecture/source training from main ResNet20.',created_utc=now()))
mod=load('note_author_resnet',UPSTREAM/'models/ResNet.py');norm=load('note_author_norm',UPSTREAM/'utils/normalize_layer.py')
net=iabn.convert_iabn(mod.ResNet18());net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True),strict=True)
net=torch.nn.Sequential(norm.get_normalize_layer('cifar10'),net).eval()
before={k:v.detach().clone() for k,v in net.state_dict().items()}
data=cifar('cifar10',False);y=np.asarray(data.targets);ids=cifar_heldout_ids(y)[1];parts=[];start=time.time()
with torch.no_grad():
 for i in range(0,len(ids),64):
  x=torch.from_numpy(data.data[ids[i:i+64]].copy()).permute(0,3,1,2).float()/255;parts.append(net(x))
assert all(torch.equal(v,net.state_dict()[k]) for k,v in before.items())
z=torch.cat(parts).numpy();pred=z.argmax(1);assert np.isfinite(z).all()
np.savez_compressed(p/'predictions.npz',logits=z,predictions=pred,labels=y[ids],indices=ids)
r=dict(complete=True,diagnostic_only=True,source_seed=0,architecture='official_NOTE_ResNet18',source_trained_with_IABN=True,post_hoc=True,device='CPU',samples=len(ids),metrics=metrics(pred,y[ids]),unchanged_model_state=True,seconds=time.time()-start,stream_sha256=ahash(ids),labels_sha256=ahash(y[ids]),raw_sha256=sha(p/'predictions.npz'),script_sha256=sha(Path(__file__)),completed_utc=now())
atomic(p/'COMPLETE.json',r);print(json.dumps(r),flush=True)
