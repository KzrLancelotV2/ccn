"""Source-only method-port gates, independent of target accuracy."""
import argparse, gc, copy
from audio_v1.common import *
from audio_v1.ports import build, augment, CCN
from audio_v1.prepare import cap_rows, mel_data
from audio_v1.corruptions import CorruptedWaves, author, transform
from src.normalization import MomentPredictor, output_em
from src.baselines import official_modules, BalancedPre

def state_of(obj):
    if isinstance(obj,CCN):return {**{'w.'+k:v for k,v in obj.warm.state_dict().items()},**{'c.'+k:v for k,v in obj.corrector.model.state_dict().items()}}
    if hasattr(obj,'state_dict'):return obj.state_dict()
    return obj.model.model.state_dict()

def state_digest(obj):
    h=hashlib.sha256()
    for k,v in sorted(state_of(obj).items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def run(ds,fold,pilot=False):
    torch.set_num_threads(8);seed_all(1701);name=job_name(ds,fold);dest=CKPT/name
    cal=torch.load(dest/'calibration.pt',map_location='cpu',weights_only=False)
    assert cal['checkpoint_sha256']==digest(dest/'best.pt')
    rows=cap_rows(prepare_splits(ds,fold)['roles']['temperature_check'],4)
    model=new_model(ds,checkpoint=dest/'best.pt');xx,yy=mel_data(rows,ds,model);x=xx[:64].cuda()
    with torch.no_grad():source=model(x)
    mp=MomentPredictor(copy.deepcopy(model),cal['moments'],classes(ds))
    with torch.no_grad():
        mp.configure('ccn',torch.full((classes(ds),),1/classes(ds),device='cuda'),alpha=0.0);zero=mp.model(x)
    assert torch.allclose(zero,source,atol=2e-4,rtol=2e-4),'CCN alpha zero must recover source'
    result={'status':'passed','source_sha256':digest(dest/'best.pt'),'ccn_zero_max_error':float((zero-source).abs().max()),'methods':{},'corruptions':{}}
    del mp;torch.cuda.empty_cache()
    for method in CFG['methods']:
        seed_all(2701);adapter=build(method,ds,fold,cal);before=state_digest(adapter)
        with torch.no_grad():z=adapter(x)
        assert z.shape==(len(x),classes(ds)) and torch.isfinite(z).all(),method
        native=z.clone();em=output_em(z,cal['source_prior'].cuda())
        assert torch.equal(native,z),'Output EM modified native logits'
        assert torch.isfinite(em).all()
        after=state_digest(adapter)
        for v in state_of(adapter).values():
            if v.is_floating_point():assert torch.isfinite(v).all(),(method,'nonfinite state')
        if method=='source':assert before==after and torch.allclose(z,source,atol=1e-5,rtol=1e-5)
        if method in ('balanced_bn','tribe','amaut_port'):
            assert torch.allclose(z,source,atol=2e-4,rtol=2e-4),(method,'prediction must precede state update')
        first=z.detach().cpu();del adapter,z,em;gc.collect();torch.cuda.empty_cache()
        # Rebuild from checkpoint with the same initialization/augmentation seed.
        seed_all(2701);adapter=build(method,ds,fold,cal)
        with torch.no_grad():reset=adapter(x).detach().cpu()
        assert torch.allclose(first,reset,atol=2e-4,rtol=2e-4),(method,'reset reproducibility')
        result['methods'][method]={'finite':True,'reset_max_error':float((first-reset).abs().max()),'state_changed':before!=after,'output_em_is_postprocessing':True}
        del adapter;gc.collect();torch.cuda.empty_cache()
        print('VALIDATED',name,method,flush=True)
    # Compare the two actual warmup streams, including their second-batch state.
    _,_,layers,_,_=official_modules();a=CFG['adaptation']
    ccn=build('ccn',ds,fold,cal);balanced=BalancedPre(copy.deepcopy(model),classes(ds),a['eta'],a['gamma'],layers)
    with torch.no_grad():
        for xb in (x,x.flip(0)):
            ccn(xb);bz=balanced(xb);assert torch.allclose(ccn.last['warmup'],bz,atol=1e-5,rtol=1e-5)
    result['ccn_warmup_stream_parity']=True
    # Clean waveform preprocessing must be identical in training/evaluation.
    row=rows[:1];clean=CorruptedWaves(row,ds,'clean',1)[0][0];plain=Waves(row,ds)[0][0]
    assert torch.equal(clean,plain),'Source and evaluation preprocessing differ'
    # Validate every transform on a source-only clip; no target labels or scores.
    scope=json.loads((HERE/'pilot_scope.json').read_text()) if pilot else None
    kinds=sorted({c for c,l in scope['conditions'] if c!='clean'}) if pilot else CFG['corruptions'][ds]
    for kind in kinds:
        for level in ([l for c,l in scope['conditions'] if c==kind] if pilot else (1,2)):
            sample=CorruptedWaves(row,ds,kind,level);v,_=sample[0];w,_=sample[0]
            assert torch.equal(v,w),(kind,level,'non-deterministic clip generation')
            assert len(v)==samples(ds) and torch.isfinite(v).all()
            assert not torch.equal(v,plain),(kind,level,'identity corruption')
            result['corruptions'][f'{kind}_{level}']={'finite':True,'deterministic':True,'samples':len(v)}
    result['protocol_sha256']=digest(HERE/'protocol.json')
    result['code_sha256']={p.name:digest(p) for p in HERE.glob('*.py')}
    result['scope']='audio_pilot_v1' if pilot else 'full'
    if pilot:result['pilot_scope_sha256']=digest(HERE/'pilot_scope.json')
    atomic_json(MAN/(name+('_pilot_validated.json' if pilot else '_validated.json')),result)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset');ap.add_argument('--fold',type=int,default=0);ap.add_argument('--pilot',action='store_true');a=ap.parse_args();run(a.dataset,a.fold,a.pilot)
