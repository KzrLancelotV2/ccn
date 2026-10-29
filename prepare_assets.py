"""Download only selected missing vision datasets/models; never starts experiments."""
import argparse,sys,json,importlib.util,pathlib,tarfile
P=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,default=P/'experiment');p.add_argument('--datasets',nargs='+',choices=['cifar10','cifar100','tiny'],default=['cifar10']);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
r=a.root.resolve()
snapshot=P/'server_source_and_results.tar.gz'
if not (r/'scripts/prepare_assets.py').exists():
 if not snapshot.exists():raise SystemExit('Missing server source snapshot')
 r.mkdir(parents=True,exist_ok=True)
 with tarfile.open(snapshot) as t:t.extractall(r,filter='data')
for d in ['downloads','data','checkpoints','logs','manifests']: (r/d).mkdir(exist_ok=True)
sys.path.insert(0,str(r/'scripts'))
spec=importlib.util.spec_from_file_location('asset_impl',r/'scripts/prepare_assets.py');assets=importlib.util.module_from_spec(spec);spec.loader.exec_module(assets);assets.R=r
sys.modules['prepare_assets']=assets
spec=importlib.util.spec_from_file_location('tiny_assets',r/'scripts/prepare_tiny.py');tiny=importlib.util.module_from_spec(spec);spec.loader.exec_module(tiny)
jobs=[]
for d in a.datasets:
 if d=='tiny':
  jobs+=tiny.ASSETS
 else:
  names={d,d+'c',d+'_resnet20'}
  jobs += [dict(x,reuse=None) for x in assets.A if x['name'] in names]
for x in jobs:
 if x['name']=='tiny_imagenet': x['url']='https://image-net.org/data/tiny-imagenet-200.zip'
 print(x['name'],x['url'])
 if a.dry_run:continue
 marker=r/'manifests'/('asset_'+x['name']+'.json')
 # Snapshot ready flags are historical. Revalidate local archive before reuse.
 if marker.exists():marker.replace(marker.with_suffix('.historical.json'))
 assets.fetch(x)
 state=json.loads(marker.read_text())
 if state.get('status')!='ready':raise SystemExit('Asset preparation failed: '+x['name'])
if 'tiny' in a.datasets and not a.dry_run:
 spec=importlib.util.spec_from_file_location('tiny_model',r/'scripts/prepare_tiny_model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 m.R=r;m.DEST=r/'checkpoints/ckpt-TinyImagenet200-ResNet18.pth';m.MANIFEST=r/'manifests/tiny_model.json';m.main()
if not a.dry_run and (r/'portable_symlinks.json').exists():
 original='/liuyunfan/kasra/ccn-vision-audio'
 for rel,target in json.loads((r/'portable_symlinks.json').read_text()).items():
  link=r/rel
  dest=pathlib.Path(str(target).replace(original,str(r)))
  if not dest.is_absolute():dest=(link.parent/dest).resolve()
  if not dest.is_relative_to(r) or not dest.exists():continue
  if link.exists() or link.is_symlink():continue
  link.parent.mkdir(parents=True,exist_ok=True)
  link.symlink_to(dest,target_is_directory=dest.is_dir())
print('Dry run complete'  if a.dry_run else 'Selected assets prepared; no GPU experiment launched')
