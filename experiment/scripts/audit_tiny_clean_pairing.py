"""CPU-only content diagnostic for clean/corrupted identity pairing."""
from pathlib import Path
import json,datetime,numpy as np
from PIL import Image
r=Path(__file__).resolve().parents[1];o=r/'results/tiny_v1';clean=r/'data/tiny_imagenet/tiny-imagenet-200';corr=r/'data/tiny_imagenetc/Tiny-ImageNet-C'
i=json.loads((o/'inventory.json').read_text());annotations=dict(line.split()[:2] for line in (clean/'val/val_annotations.txt').read_text().splitlines())
def im(p):
    with Image.open(p) as x:return np.asarray(x.convert('RGB'),dtype=np.float32)
rows=[]
for at in [0,50,100,1000,3000,5000]:
    name=i['test_filenames'][at];cls=i['classes'][i['test_labels'][at]];x=im(corr/'gaussian_noise/1'/cls/name)
    same=im(clean/'test/images'/name);candidates=[n for n,c in annotations.items() if c==cls]
    errors=sorted((float(np.mean((x-im(clean/'val/images'/n))**2)),n) for n in candidates)
    rows.append(dict(corruption_filename=name,class_name=cls,same_filename_test_mse=float(np.mean((x-same)**2)),nearest_val=errors[:2]))
result=dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Six deterministic source-image identity probes, not a full mapping or performance experiment',probes=rows)
(o/'clean_pairing_diagnostic.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
