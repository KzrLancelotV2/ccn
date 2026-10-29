"""Source-only semantic/numerical gates; stop before target dispatch on failure."""
import argparse,copy,ast,gc,time
from src.normalization import MomentPredictor,corrected_moments,estimate_prior
from .common import *
from .ports import Warmup,build,call

def inputs():
    data=source_data();ids=np.arange(0,len(data),500)[:144]
    xs=[x.cuda() for x,y in loader(data,ids,workers=0)]
    return xs+[xs[-1][:15]] # Full streams end in 16; moderate streams end in 15.

@torch.no_grad()
def foundation():
    xs=inputs();a=model();b=model(original=True);errs=[]
    for x in (xs[0],xs[-1]):
        z=a(x);expected=b(x);torch.testing.assert_close(z,expected,atol=2e-4,rtol=2e-4)
        assert torch.equal(z.argmax(-1),expected.argmax(-1));errs.append(float((z-expected).abs().max()))
    # Positive-affine synthetic recovery, independently of the neural network.
    mm=torch.tensor([1.,-2.],device='cuda',dtype=torch.float64);mv=torch.tensor([2.,3.],device='cuda',dtype=torch.float64)
    sm=torch.tensor([3.,4.],device='cuda',dtype=torch.float64);sv=torch.tensor([5.,6.],device='cuda',dtype=torch.float64)
    scale=torch.tensor([1.3,.7],device='cuda',dtype=torch.float64);offset=torch.tensor([-.4,2.],device='cuda',dtype=torch.float64)
    cm,cv=corrected_moments(scale*mm+offset,scale.square()*mv,mm,mv,sm,sv)
    torch.testing.assert_close(cm,scale*sm+offset);torch.testing.assert_close(cv,scale.square()*sv)
    row=dict(passed=True,protocol_sha256=protocol_sha(),model_graph_max_errors=errs,prediction_mismatches=0,positive_affine_recovery=True,source_only=True,checked_utc=now())
    atomic(OUT/'foundation_validation.json',row);stage('foundation_validation_passed',**row)

@torch.no_grad()
def ccn_semantics():
    xs=inputs();moments=source_load('moments')['moments'];base=model();p=MomentPredictor(model(),moments,200)
    # Actual pre-existing local AdaptiveBN, evaluated on this new architecture.
    tree=ast.parse((HERE/'reference_ccn_core.py').read_text());tree.body=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('AdaptiveBN','estimate_prior')]
    scope={'torch':torch,'nn':nn,'F':F,'np':np,'corrected_moments':corrected_moments}
    exec(compile(tree,'reference_ccn_core.py','exec'),scope)
    reference=model();layers=[(n,m) for n,m in reference.named_modules() if isinstance(m,nn.BatchNorm2d)]
    for i,(name,bn) in enumerate(layers,1): reference.set_submodule(name,scope['AdaptiveBN'](bn,name,i,len(layers),moments))
    warm=Warmup();initial={k:v.clone() for k,v in warm.w.model.state_dict().items()};weights={k:v.clone() for k,v in warm.w.model.named_parameters()}
    errors=[];zero_errors=[];warm_errors=[];first=None
    for x in xs:
        before={k:v.clone() for k,v in warm.w.model.state_dict().items()};w=warm.predict(x)
        assert all(torch.equal(v,before[k]) for k,v in warm.w.model.state_dict().items())
        if first is None:
            first=w.clone();torch.testing.assert_close(w,base(x),atol=2e-4,rtol=2e-4);warm_errors.append(float((w-base(x)).abs().max()))
        q=estimate_prior(w/source_load('temperature')['temperature'])
        oldq=scope['estimate_prior'](w/source_load('temperature')['temperature'],len(x),'em')[0]
        torch.testing.assert_close(q,oldq,atol=1e-7,rtol=2e-5)
        p.configure('ccn',q,alpha=0);zero=p.model(x);s=base(x)
        torch.testing.assert_close(zero,s,atol=2e-4,rtol=2e-4);assert torch.equal(zero.argmax(-1),s.argmax(-1));zero_errors.append(float((zero-s).abs().max()))
        for mode in ['ccn','hybrid']:
            p.configure(mode,q,alpha=.5)
            for layer in reference.modules():
                if isinstance(layer,scope['AdaptiveBN']): layer.mode=mode;layer.prior=q[None];layer.group_size=len(x);layer.alpha=.5
            z=p.model(x);old=reference(x);torch.testing.assert_close(z,old,atol=2e-4,rtol=2e-4)
            assert torch.equal(z.argmax(-1),old.argmax(-1));errors.append(float((z-old).abs().max()))
        warm.update(x,w)
    assert any(not torch.equal(v,initial[k]) for k,v in warm.w.model.state_dict().items())
    assert all(torch.equal(v,weights[k]) for k,v in warm.w.model.named_parameters())
    warm.w.model.load_state_dict(initial);warm.w.model.eval();torch.testing.assert_close(first,warm.predict(xs[0]),atol=0,rtol=0)
    return dict(alpha_zero_max_errors=zero_errors,reference_ccn_hybrid_max_errors=errors,first_warmup_max_errors=warm_errors,predict_does_not_update=True,update_changes_memory=True,weights_frozen=True,reset_exact=True)

def adapter_gate(method):
    xs=inputs();records=[];start=time.time()
    for replay in range(2):
        seed(101);p=build(method);seed(101);zs=[]
        for x in xs:
            out=call(p,x)
            for z in out.values(): assert z.shape==(len(x),200) and torch.isfinite(z).all(),method
            zs.append({k:v.detach().cpu() for k,v in out.items()})
        records.append(zs);del p;gc.collect();torch.cuda.empty_cache()
    for a,b in zip(*records):
        assert set(a)==set(b)
        for k in a: torch.testing.assert_close(a[k],b[k],atol=0,rtol=0)
    return dict(method=method,passed=True,finite_logits=True,deterministic_reset_replay=True,batch_sizes=[len(x) for x in xs],source_only=True,seconds=time.time()-start)

def adapters(ttn_only=False):
    checks=[]
    if not ttn_only:
        semantics=ccn_semantics();gc.collect();torch.cuda.empty_cache()
    else: semantics={}
    methods=['ttn'] if ttn_only else [m for m in CFG['methods'] if m!='ttn']
    for method in methods:
        check=adapter_gate(method);checks.append(check);stage('adapter_validation',last=method,checks=checks)
    row=dict(passed=True,protocol_sha256=protocol_sha(),ccn_semantics=semantics,checks=checks,checked_utc=now())
    atomic(OUT/('ttn_validation.json' if ttn_only else 'adapter_validation.json'),row)

@torch.no_grad()
def released_validation():
    # After method/calibration freeze: checkpoint identity/preprocessing sanity only.
    frozen();destination=OUT/'released_validation.json'
    if destination.exists():
        measured=json.loads(destination.read_text())
        if measured['passed']:return
        # Preserve a failed release-metadata comparison. A separately audited
        # upstream reproduction may establish that this is not a port error.
        disposition=json.loads((OUT/'checkpoint_validation_disposition.json').read_text())
        audit=json.loads((OUT/'released_checkpoint_parity.json').read_text())
        assert disposition['proceed_with_documented_metadata_discrepancy']
        assert disposition['released_validation_sha256']==sha(destination)
        assert disposition['parity_audit_sha256']==sha(OUT/'released_checkpoint_parity.json')
        assert audit['raw_sha256']==sha(OUT/'released_checkpoint_parity.npz')
        assert audit['passed'] and audit['prediction_mismatches']==0 and audit['examples']==10000
        assert audit['preprocessing_exact'] and audit['labels_exact'] and not audit['settings_changed']
        assert audit['checkpoint_sha256']==CFG['checkpoint_sha256']
        assert audit['ported_accuracy']==audit['upstream_accuracy']==measured['accuracy']
        stage('released_checkpoint_upstream_parity_verified',accuracy=measured['accuracy'],metadata_tolerance_passed=False,disposition='Proceed with documented release metadata discrepancy; no scientific settings changed')
        return
    annotations=[line.split('\t')[:2] for line in (CLEAN/'val/val_annotations.txt').read_text().splitlines()]
    mapping={c:i for i,c in enumerate(inventory()['classes'])}
    net=model();correct=count=0
    for at in range(0,len(annotations),64):
        part=annotations[at:at+64]
        from .prepare import decode
        x=torch.from_numpy(np.stack([decode(CLEAN/'val/images'/n) for n,c in part])).permute(0,3,1,2).float().cuda()/255
        y=torch.tensor([mapping[c] for n,c in part],device='cuda');correct+=int((net(x).argmax(-1)==y).sum());count+=len(part)
    accuracy=correct/count;passed=abs(accuracy-.6413)<=.001
    atomic(destination,dict(passed=passed,accuracy=accuracy,reported_checkpoint_accuracy=.6413,tolerance_pp=.1,examples=count,checked_after_freeze=True,used_for_parameter_selection=False,checked_utc=now()))
    assert passed,'Released checkpoint validation differs by >0.1pp; inspect preprocessing/identity before benchmark'
    stage('released_checkpoint_validation_passed',accuracy=accuracy)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['foundation','adapters','ttn','released_validation']);a=p.parse_args();setup()
    if a.phase=='foundation':foundation()
    elif a.phase=='released_validation':released_validation()
    else:adapters(a.phase=='ttn')
