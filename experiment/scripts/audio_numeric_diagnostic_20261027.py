import copy,json,torch
from audio_v1.common import new_model,CKPT,prepare_splits,seed_all
from audio_v1.prepare import cap_rows,mel_data
from src.normalization import MomentPredictor
from src.baselines import BalancedPre,official_modules
torch.set_num_threads(6);seed_all(1701)
cal=torch.load(CKPT/'speech/calibration.pt',map_location='cpu',weights_only=False)
m=new_model('speech',checkpoint=CKPT/'speech/best.pt')
rows=cap_rows(prepare_splits('speech')['roles']['temperature_check'],2)
x,y=mel_data(rows,'speech',m);x=x[:64].cuda()
mp=MomentPredictor(copy.deepcopy(m),cal['moments'],35)
_,_,layers,_,_=official_modules();bb=BalancedPre(copy.deepcopy(m),35,.05,.1,layers).eval()
records=[]
for tf32 in [True,False]:
 torch.backends.cudnn.allow_tf32=tf32;torch.backends.cuda.matmul.allow_tf32=tf32
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 with torch.no_grad():
  z=m(x);mp.configure('source');s=mp.model(x)
  mp.configure('ccn',x.new_full((35,),1/35),alpha=0);a=mp.model(x);b=bb.model(x)
 records.append({'tf32':tf32,'source_wrapper_max':float((s-z).abs().max()),'zero_max':float((a-z).abs().max()),'zero_close':bool(torch.allclose(a,z,atol=2e-4,rtol=2e-4)),'balanced_max':float((b-z).abs().max()),'balanced_close':bool(torch.allclose(b,z,atol=2e-4,rtol=2e-4))})
print(json.dumps(records,indent=2),flush=True)
