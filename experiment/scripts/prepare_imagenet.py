"""Official source data, downloaded on the server and publisher-MD5 checked."""
import concurrent.futures,json,subprocess,time
from pathlib import Path
from range_download import download
from prepare_assets import digest,save,verified
R=Path(__file__).resolve().parents[1]
ASSETS=[
 ('imagenet_train','ILSVRC2012_img_train.tar','1d675b47d978889d74fa0da5fadfb00e'),
 ('imagenet_val','ILSVRC2012_img_val.tar','29b22e2961454d5413ddabcf34fc5622'),
 ('imagenet_devkit','ILSVRC2012_devkit_t12.tar.gz','fa75699e90414af021442c21a62c3abf')]
def fetch(row):
 name,filename,md5=row
 a=dict(name=name,filename=filename,url='https://image-net.org/data/ILSVRC/2012/'+filename,checksum='md5:'+md5)
 dst=R/'downloads'/filename
 for attempt in range(5):
  try:
   if not verified(dst,a['checksum']):
    part=dst.with_name(dst.name+'.part');save(a,'downloading',partial=str(part))
    download(a['url'],part,workers=4)
    if not verified(part,a['checksum']):raise ValueError('Publisher MD5 mismatch')
    part.replace(dst)
   save(a,'ready',path=str(dst),sha256=digest(dst,'sha256'),bytes=dst.stat().st_size,checksum_verified=True)
   return dst
  except Exception as e:
   save(a,'failed',error=repr(e))
   if attempt==4:raise
   time.sleep(60)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:paths=list(pool.map(fetch,ASSETS))
 root=R/'data/imagenet';root.mkdir(exist_ok=True)
 for p in paths:
  link=root/p.name
  if not link.exists():link.symlink_to(p)
 subprocess.run([str(R/'.venv/bin/python'),'-c',
  "from torchvision.datasets import ImageNet; from pathlib import Path; import json; r=Path('data/imagenet'); a=ImageNet(str(r),split='train'); b=ImageNet(str(r),split='val'); assert len(a)==1281167 and len(b)==50000; Path('manifests/asset_imagenet.json').write_text(json.dumps(dict(status='ready',path=str(r.resolve()),train_samples=len(a),val_samples=len(b),classes=1000,checksum_verified=True),indent=2)); print('IMAGENET_READY')"],cwd=R,check=True)
