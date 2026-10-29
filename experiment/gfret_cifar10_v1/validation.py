"""Source-only checks and transparent non-finite monitoring; no loss substitutions."""
from copy import deepcopy
import numpy as np
import torch
import torch.nn.functional as F
from .official import build, DividedModel

LOSS_NAMES=['feature_embedding_loss','pseudo_label_negative_loss','ent_loss']

def checked_forward(adapter,x):
    values={}
    # Observe exactly the author-computed losses, without changing their gradients.
    for name in LOSS_NAMES:
        original=getattr(adapter,name)
        def observed(*args,_fn=original,_name=name,**kwargs):
            loss=_fn(*args,**kwargs)
            assert torch.isfinite(loss).all(), 'Nonfinite author loss: '+_name
            values[_name]=float(loss.detach())
            return loss
        setattr(adapter,name,observed)
    try:
        z=adapter(x).detach()
    finally:
        for name in LOSS_NAMES: delattr(adapter,name)
    assert all(torch.isfinite(p).all() for p in adapter.model.parameters()),'Nonfinite updated parameter'
    assert torch.isfinite(z).all()
    assert len(adapter.supports)<=adapter.num_classes*adapter.filter_K
    return z,[values[n] for n in LOSS_NAMES]

def validate_source(fp):
    from src.models import vision_model
    from src.data import cifar
    from .run import OUT,atomic,now
    ds=cifar('cifar10',True)
    ids=np.arange(168)
    # Also test homogeneous-class source batches; labels only construct this diagnostic.
    ids=np.concatenate([ids,np.flatnonzero(np.asarray(ds.targets)==0)[:168]])
    x=torch.from_numpy(np.array(ds.data[ids],copy=True)).permute(0,3,1,2).float().cuda()/255
    batches=[x[:64],x[64:128],x[128:168],x[168:232],x[232:296],x[296:]]
    model=vision_model('cifar10','resnet20','cuda')
    split=DividedModel(deepcopy(model)).eval()
    with torch.no_grad():
        maxerr=max(float((model(b)-split(b)).abs().max()) for b in batches)
    assert maxerr==0.,maxerr
    a=build(model)
    frozen={n:p.detach().clone() for n,p in a.model.named_parameters() if not p.requires_grad}
    train_before={n:p.detach().clone() for n,p in a.model.named_parameters() if p.requires_grad}
    outputs=[]; losses=[]; grapherr=0.; support_states=[]
    for b in batches:
        with torch.no_grad():
            features=a.featurizer(b); expected=a.classifier(features)
            pos,neg=a.Compute_presentation(features)
            norm=F.normalize(features,dim=0)
            off=norm.T@norm-torch.eye(norm.shape[1],device=norm.device)
            degree=off.abs().sum(1)
            assert (degree>0).all(), 'Zero-degree author graph on source data'
            scale=degree.rsqrt()
            independent=features@(scale[:,None]*off*scale[None,:])
            grapherr=max(grapherr,float((neg-independent).abs().max()))
            torch.testing.assert_close(pos,features,rtol=1e-6,atol=1e-6)
            torch.testing.assert_close(neg,independent,rtol=2e-5,atol=2e-5)
        out,ls=checked_forward(a,b)
        assert torch.equal(out,expected),'Returned readout differs from pre-update classifier'
        assert all(torch.isfinite(p.grad).all() for p in a.model.parameters() if p.grad is not None)
        outputs.append(out);losses.append(ls);support_states.append(a.supports.detach().clone())
    for n,p in a.model.named_parameters():
        if n in frozen: assert torch.equal(p,frozen[n]),n
    assert any(not torch.equal(p,train_before[n]) for n,p in a.model.named_parameters() if n in train_before)
    # GFRET has no reset API. Our stream reset is reconstruction from the same source.
    fresh=build(vision_model('cifar10','resnet20','cuda'))
    for b,z,memory in zip(batches,outputs,support_states):
        replay,_=checked_forward(fresh,b)
        assert torch.equal(replay,z)
        assert torch.equal(fresh.supports,memory)
    for pa,pb in zip(a.model.parameters(),fresh.model.parameters()): assert torch.equal(pa,pb)
    atomic(OUT/'VALIDATED.json',dict(passed=True,fingerprint=fp,source_only=True,
        source_wrapper_max_error=maxerr,graph_formula_max_error=grapherr,
        exact_reconstruction_replay=True,original_preupdate_readout=True,non_bn_parameters_frozen=True,
        bn_affine_parameters_updated=True,finite_losses_and_gradients=True,
        source_batches=['mixed64','mixed64','mixed40','single_class64','single_class64','single_class40'],
        author_algorithm_unmodified=True,source_losses=losses,validated_utc=now()))
    del a,fresh,x,model,split;torch.cuda.empty_cache()
