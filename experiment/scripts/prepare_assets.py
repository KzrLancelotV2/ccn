import pathlib,json,hashlib,subprocess,tarfile,zipfile,concurrent.futures,datetime,re,shutil,time
from range_download import download
R=pathlib.Path(__file__).resolve().parents[1]
A=[]
def add(name,url,filename,checksum=None,extract=None,reuse=None):
 A.append(dict(name=name,url=url,filename=filename,checksum=checksum,extract=extract,reuse=reuse))
for name,tail,prefix in [('cifar10_resnet20','cifar10_resnet20-4118986f.pt','4118986f'),('cifar10_resnet56','cifar10_resnet56-187c023a.pt','187c023a'),('cifar100_resnet20','cifar100_resnet20-23dac2f1.pt','23dac2f1')]:
 add(name,'https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/'+tail,tail,'sha256_prefix:'+prefix)
add('resnet50','https://download.pytorch.org/models/resnet50-11ad3fa6.pth','resnet50-11ad3fa6.pth','sha256_prefix:11ad3fa6')
add('cifar10','https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz','cifar-10-python.tar.gz','md5:c58f30108f718f92721af3b95e74349a','cifar10',None)
add('cifar100','https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz','cifar-100-python.tar.gz','md5:eb9058c3a382ffc7106e4002c42a8d85','cifar100',None)
add('cifar10c','https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1','CIFAR-10-C.tar','md5:56bf5dcef84df0e2308c6dcbcbbd8499','cifar10c')
add('cifar100c','https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1','CIFAR-100-C.tar','md5:11f0ed0f1191edbf9fa23466ae6021d3','cifar100c')
def digest(path,alg):
 h=hashlib.new(alg)
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def verified(path,spec):
 if not path.is_file():return False
 if not spec:return True
 alg,val=spec.split(':',1)
 return digest(path,alg.replace('_prefix','')).startswith(val)
def save(a,state,**kw):
 obj=dict(a,status=state,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw)
 p=R/'manifests'/('asset_'+a['name']+'.json')
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
 print(a['name'],state,kw.get('error',''),flush=True)
def fetch(a):
 stamp=R/'manifests'/('asset_'+a['name']+'.json')
 if stamp.exists() and json.loads(stamp.read_text()).get('status')=='ready':return
 dest=R/'downloads'/a['filename']
 try:
  save(a,'checking')
  external=pathlib.Path(a['reuse']) if a.get('reuse') else None
  if external and verified(external,a['checksum']):
   if not dest.exists():dest.symlink_to(external)
   save(a,'reused',local_archive=str(external))
  elif not verified(dest,a['checksum']):
   partial=dest.with_name(dest.name+'.part')
   save(a,'downloading',partial=str(partial))
   url=a['url']
   m=re.match(r'https://zenodo.org/records/(\d+)/files/([^?]+)',url)
   if m:
    url='https://zenodo.org/api/records/'+m[1]+'/files/'+m[2]+'/content'
    download(url,partial,workers=4)
   elif a['name']=='speech_commands_v2':
    download(url,partial,workers=4)
   else:
    with (R/'logs'/('download_'+a['name']+'.log')).open('a') as log:
     cmd=['curl','-L','--fail','--retry','12','--retry-delay','10','--connect-timeout','20','--speed-time','120','--speed-limit','1024','-C','-','-o',str(partial),url]
     subprocess.run(cmd,stdout=log,stderr=log,check=True)

   if not verified(partial,a['checksum']):raise ValueError('Checksum mismatch; partial retained')
   partial.replace(dest)
   chunks=partial.with_name(partial.name+'.chunks')
   if chunks.exists():
    assert chunks.resolve().is_relative_to((R/'downloads').resolve())
    shutil.rmtree(chunks)
  actual_sha=digest(dest,'sha256')
  if a['extract']:
   save(a,'extracting',bytes=dest.stat().st_size,sha256=actual_sha)
   target=R/'data'/a['extract'];target.mkdir(exist_ok=True)
   if a['filename'].endswith('.zip'):
    with zipfile.ZipFile(dest) as z:
     for n in z.namelist():
      if not (target/n).resolve().is_relative_to(target.resolve()):raise ValueError('Unsafe zip member')
     z.extractall(target)
   else:
    with tarfile.open(dest) as t:t.extractall(target,filter='data')
   path=str(target)
  else:
   link=R/'checkpoints'/a['filename']
   if not link.exists():link.symlink_to(dest)
   path=str(link)
  save(a,'ready',bytes=dest.stat().st_size,sha256=actual_sha,path=path,checksum_verified=bool(a['checksum']))
 except Exception as e:save(a,'failed',error=str(e))
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('--workers',type=int,default=4);p.add_argument('--only',nargs='*')
 args=p.parse_args()
 (R/'manifests/assets_requested.json').write_text(json.dumps(A,indent=2))
 jobs=[a for a in A if not args.only or a['name'] in args.only]
 for attempt in range(3):
  pending=[a for a in jobs if not (R/'manifests'/('asset_'+a['name']+'.json')).exists() or json.loads((R/'manifests'/('asset_'+a['name']+'.json')).read_text()).get('status')!='ready']
  if not pending:break
  if attempt:time.sleep(60)
  with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(fetch,pending))
 print('ASSET_QUEUE_FINISHED',flush=True)
