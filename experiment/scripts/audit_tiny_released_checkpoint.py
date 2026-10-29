"""Diagnose release metadata discrepancy without selecting any model settings."""
import ast, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tiny_v1.common import *
from tiny_v1.prepare import decode

@torch.no_grad()
def main():
    setup(); frozen()
    ref=ROOT/'reference/tiny_resnet18_nbdt/nbdt/data/imagenet.py'
    tree=ast.parse(ref.read_text())
    tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('TinyImagenet200','_TinyImagenet200Train','_TinyImagenet200Val')]
    scope={'os':os,'datasets':datasets,'transforms':T,'Dataset':Dataset}
    exec(compile(tree,str(ref),'exec'),scope)
    cls=scope['TinyImagenet200']
    upstream=cls(root=str(CLEAN.parent),train=False,transform=cls.transform_val())
    assert upstream.classes==inventory()['classes'] and len(upstream)==10000
    mapping={c:i for i,c in enumerate(inventory()['classes'])}
    labels=dict(line.split()[:2] for line in (CLEAN/'val/val_annotations.txt').read_text().splitlines())
    a=model();b=model(original=True);max_error=0.;mismatches=0;correct_a=0;correct_b=0;count=0
    all_a=[];all_b=[];all_y=[];names=[]
    for at in range(0,len(upstream),64):
        stop=min(at+64,len(upstream));items=[upstream[i] for i in range(at,stop)]
        xref_cpu=torch.stack([x for x,y in items]);xref=xref_cpu.cuda();y=torch.tensor([y for x,y in items],device='cuda')
        paths=[Path(upstream.dataset.samples[i][0]) for i in range(at,stop)]
        direct_cpu=torch.from_numpy(np.stack([decode(p) for p in paths])).permute(0,3,1,2).float()/255
        direct=direct_cpu.cuda()
        assert torch.equal(y,torch.tensor([mapping[labels[p.name]] for p in paths],device='cuda'))
        torch.testing.assert_close((direct_cpu-a.mean.cpu())/a.std.cpu(),xref_cpu,atol=0,rtol=0)
        # Upstream normalizes on CPU; the port uses GPU floating-point arithmetic.
        torch.testing.assert_close((direct-a.mean)/a.std,xref,atol=1e-6,rtol=1e-6)
        za=a(direct);zb=b.model(xref)
        torch.testing.assert_close(za,zb,atol=2e-4,rtol=2e-4)
        pa=za.argmax(-1);pb=zb.argmax(-1)
        mismatches+=int((pa!=pb).sum());max_error=max(max_error,float((za-zb).abs().max()))
        correct_a+=int((pa==y).sum());correct_b+=int((pb==y).sum());count+=len(y)
        all_a.append(pa.cpu().numpy());all_b.append(pb.cpu().numpy());all_y.append(y.cpu().numpy());names.extend(p.name for p in paths)
        if count%2048==0:print(json.dumps(dict(examples=count,matched=mismatches==0)),flush=True)
    assert mismatches==0 and correct_a==correct_b
    old=json.loads((OUT/'released_validation.json').read_text())
    assert abs(correct_a/count-old['accuracy'])<1e-12
    raw=OUT/'released_checkpoint_parity.npz'
    save_npz(raw,ported=np.concatenate(all_a),upstream=np.concatenate(all_b),labels=np.concatenate(all_y),filenames=np.asarray(names))
    row=dict(passed=True,examples=count,ported_accuracy=correct_a/count,upstream_accuracy=correct_b/count,prediction_mismatches=mismatches,max_logit_error=max_error,preprocessing_exact=True,labels_exact=True,original_metadata_tolerance_passed=False,metadata_accuracy=old['reported_checkpoint_accuracy'],frozen_sha256=sha(OUT/'FROZEN.json'),checkpoint_sha256=sha(CKPT),upstream_dataset_code_sha256=sha(ref),raw_sha256=sha(raw),checked_utc=now(),settings_changed=False,corruption_results_inspected=False,interpretation='Same released weights, upstream graph, validation loader and preprocessing reproduce 63.98%; historical 64.13% metadata discrepancy remains unexplained. No model or hyperparameters selected to improve validation accuracy.')
    atomic(OUT/'released_checkpoint_parity.json',row);print(json.dumps(row),flush=True)

if __name__=='__main__':main()
