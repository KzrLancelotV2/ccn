"""Run from the repository root after preparing CIFAR. Linux symlinks only."""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent;ex=R/"experiment"
def link(path,target):
    assert target.exists(),target
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.resolve()==target.resolve()
    else:path.symlink_to(target.resolve(),target_is_directory=target.is_dir())
for ds,pickle_dir,C in [("cifar10","cifar-10-batches-py","CIFAR-10-C"),("cifar100","cifar-100-python","CIFAR-100-C")]:
    for asset in [ds,ds+"c",ds+"_resnet20"]:
        p=ex/"manifests"/("asset_"+asset+".json")
        assert json.loads(p.read_text())["status"]=="ready"
    marker=json.loads((ex/"manifests"/("asset_"+ds+"_resnet20.json")).read_text())
    checkpoint=ex/"checkpoints"/marker["filename"]
    expected={'cifar10': '4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8', 'cifar100': '23dac2f1bc53fd65b9fd0bd30a46f91ab39fa16505430cc7999662237598209d'}
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=expected[ds]:
        raise ValueError(f"Incorrect source checkpoint for {ds}")
    for base in [R,ex/"reference/ccn_final_output_v1"]:
        link(base/"work/downloads"/(ds+"_resnet20.pt"),checkpoint)
    link(R/"work/data"/pickle_dir,ex/"data"/ds/pickle_dir)
    link(R/"work/data"/C,ex/"data"/(ds+"c")/C)
    (R/"work/data"/(ds+".extracted.json")).write_text(json.dumps({"validated_by":"prepare_assets.py"}))
    (R/"work/data"/(ds+"c.extracted.json")).write_text(json.dumps({"validated_by":"prepare_assets.py"}))
    link(ex/"reference/ccn_final_output_v1/work/data"/pickle_dir,ex/"data"/ds/pickle_dir)
    link(ex/"reference/ccn_final_output_v1/work/data"/C,ex/"data"/(ds+"c")/C)
    (ex/"reference/ccn_final_output_v1/work/data"/(ds+".extracted.json")).write_text(json.dumps({"validated_by":"prepare_assets.py"}))
    (ex/"reference/ccn_final_output_v1/work/data"/(ds+"c.extracted.json")).write_text(json.dumps({"validated_by":"prepare_assets.py"}))
print("CIFAR asset markers verified; study paths ready.")
