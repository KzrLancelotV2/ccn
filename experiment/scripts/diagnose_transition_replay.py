"""Bounded same-device original/current replay diagnostic; never edits frozen study."""
import os,sys,json,gc,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R))
sys.path.insert(0,str(R/'reference/native_migration/outputs/research'))
import core
from gradient_reference import native
from gradient_baselines_v2 import NativeStreams
from src.vision_study import make_predictor
from transition_robustness_v1.common import control,atomic,now,sha
import numpy as np
import torch
D=R/'results/transition_replay_diagnostic_v1';D.mkdir(exist_ok=True)
core.setup();torch.use_deterministic_algorithms(True)
x,y=core.corrupt_data('cifar10','clean',0)
controls={s:control('cifar10','clean','shuffled',s)[0] for s in [101,202,303]}
def raw(ids):return torch.as_tensor(np.ascontiguousarray(x[ids].transpose(0,3,1,2)),device='cuda').float().div_(255)
def current():return make_predictor(dict(dataset='cifar10',architecture='resnet20',method='tent',seed=202),'cuda')
def params(m):return [p.detach().cpu().clone() for p in m.parameters()]
def mismatch(pred,ref):
 at=np.flatnonzero(pred!=ref)
 return dict(count=len(at),positions=at.tolist(),first_batch=None if len(at)==0 else int(at[0]//64),accuracy=float(np.mean(pred==controls[202]['labels'])))
report=dict(started_utc=now(),environment=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name()),controls={s:sha(R/f'results/transition_robustness_v1/controls/cifar10__clean__shuffled__{s}/predictions.npz') for s in controls})
models=[current(),native('tent_adam','cifar10','resnet20')]
for a,b in zip(params(models[0]),params(models[1])):torch.testing.assert_close(a,b,rtol=0,atol=0)
report['initial_parameters_exact']=True
traces=[];logits=[[],[]];maxparam=0.
for at in range(0,9000,64):
 ids=controls[202]['indices'][at:at+64];v=raw(ids)
 with torch.no_grad():zs=[m(v).detach() for m in models]
 for k,z in enumerate(zs):logits[k].append(z.cpu().numpy())
 pd=max(float((a-b).abs().max()) for a,b in zip(params(models[0]),params(models[1])));maxparam=max(pd,maxparam)
 traces.append(dict(batch=at//64,logit_max_abs=float((zs[0]-zs[1]).abs().max()),parameter_max_abs=pd))
 if at%2048==0:print('SIDE_BY_SIDE',at,flush=True)
logits=[np.concatenate(a) for a in logits];preds=[a.argmax(1) for a in logits]
report['current_vs_original']=dict(prediction_mismatches=int(np.sum(preds[0]!=preds[1])),max_logit_difference=max(t['logit_max_abs'] for t in traces),max_parameter_difference=maxparam)
report['current_vs_saved']=mismatch(preds[0],controls[202]['tent']);report['original_vs_saved']=mismatch(preds[1],controls[202]['tent'])
np.savez_compressed(D/'side_by_side.npz',current_logits=logits[0],original_logits=logits[1],indices=controls[202]['indices'],labels=controls[202]['labels'],saved=controls[202]['tent'])
report['trace']=traces;atomic(D/'report.json',report)
del models;gc.collect();torch.cuda.empty_cache()
m=current();zs=[]
for at in range(0,9000,64):
 with torch.no_grad():zs.append(m(raw(controls[202]['indices'][at:at+64])).detach().cpu().numpy())
repeat=np.concatenate(zs)
report['same_device_repeat']=dict(logits_exact=bool(np.array_equal(repeat,logits[0])),max_abs=float(np.max(np.abs(repeat-logits[0]))),prediction_mismatches=int(np.sum(repeat.argmax(1)!=preds[0])))
del m;gc.collect();torch.cuda.empty_cache()
wrapper=NativeStreams('tent_adam','cifar10','resnet20',[101,202,303]);wrapper.reset();outputs=[[],[],[]]
for at in range(0,9000,64):
 b=min(64,9000-at);ids=np.concatenate([controls[s]['indices'][at:at+b] for s in [101,202,303]])
 z=wrapper.predict(raw(ids)).cpu().numpy().reshape(3,b,10)
 for k in range(3):outputs[k].append(z[k])
 if at%2048==0:print('ORIGINAL_GROUP',at,flush=True)
outputs=[np.concatenate(a) for a in outputs]
report['original_group']={s:dict(saved_prediction_mismatches=int(np.sum(outputs[k].argmax(1)!=controls[s]['tent'])),accuracy=float(np.mean(outputs[k].argmax(1)==controls[s]['labels']))) for k,s in enumerate([101,202,303])}
report['group_vs_single_202']=dict(logits_exact=bool(np.array_equal(outputs[1],logits[1])),max_abs=float(np.max(np.abs(outputs[1]-logits[1]))),prediction_mismatches=int(np.sum(outputs[1].argmax(1)!=preds[1])))
np.savez_compressed(D/'original_group.npz',**{f'logits_{s}':outputs[k] for k,s in enumerate([101,202,303])})
report['completed_utc']=now();report['complete']=True;atomic(D/'report.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='trace'}),flush=True)
