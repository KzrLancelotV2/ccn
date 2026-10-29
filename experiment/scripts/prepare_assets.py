import pathlib,json,hashlib,subprocess,tarfile,zipfile,concurrent.futures,datetime,re,shutil,time
from range_download import download
R=pathlib.Path('/liuyunfan/kasra/ccn-vision-audio')
A=[]
def add(name,url,filename,checksum=None,extract=None,reuse=None):
 A.append(dict(name=name,url=url,filename=filename,checksum=checksum,extract=extract,reuse=reuse))
for name,tail,prefix in [('cifar10_resnet20','cifar10_resnet20-4118986f.pt','4118986f'),('cifar10_resnet56','cifar10_resnet56-187c023a.pt','187c023a'),('cifar100_resnet20','cifar100_resnet20-23dac2f1.pt','23dac2f1')]:
 add(name,'https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/'+tail,tail,'sha256_prefix:'+prefix)
add('resnet50','https://download.pytorch.org/models/resnet50-11ad3fa6.pth','resnet50-11ad3fa6.pth','sha256_prefix:11ad3fa6')
add('panns_cnn14','https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth?download=1','Cnn14_mAP=0.431.pth','md5:541141fa2ee191a88f24a3219fff024e')
add('cifar10','https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz','cifar-10-python.tar.gz','md5:c58f30108f718f92721af3b95e74349a','cifar10','/liuyunfan/kasra/si_ood/data/downloads/cifar-10-python.tar.gz')
add('cifar100','https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz','cifar-100-python.tar.gz','md5:eb9058c3a382ffc7106e4002c42a8d85','cifar100','/liuyunfan/kasra/smi-cifar100/data/cifar-100-python.tar.gz')
add('speech_commands_v2','http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz','speech_commands_v0.02.tar.gz','sha256:af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58','speech_commands_v2')
add('urbansound8k','https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz?download=1','UrbanSound8K.tar.gz','md5:9aa69802bbf37fb986f71ec1483a196e','urbansound8k')
add('cifar10c','https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1','CIFAR-10-C.tar','md5:56bf5dcef84df0e2308c6dcbcbbd8499','cifar10c')
add('cifar100c','https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1','CIFAR-100-C.tar','md5:11f0ed0f1191edbf9fa23466ae6021d3','cifar100c')
demand={'DKITCHEN':'7ffbf52d7f4699f96927846103dc8788','NFIELD':'a740046c6f4e174e16f5d568aaec5024','STRAFFIC':'2efa87262f272bbf9ba578088e81939c','PRESTO':'b98d2e6854eeebb397f29a8ad7457092','TCAR':'4d930012796bd298932245a26189f973','OOFFICE':'7b61cc2d182d5a654cb9c3101ddd4041','DLIVING':'46741384d9e434a0bd8b3ec1830b6052','NRIVER':'54264db61d3fe073fb81f2e40e0d19b5','OHALLWAY':'fe918bbb0e63e73d09ba7f4843ef33f1','PSTATION':'d7448009f6c2aeb6ba570375df1750a3','SPSQUARE':'205d0e7b8fe74504a2f8d252fc414b9e','TMETRO':'95daf4df678e13b120e14211e6d89571'}
for k,v in demand.items():
 add('demand_'+k,'https://zenodo.org/records/1227121/files/'+k+'_16k.zip?download=1',k+'_16k.zip','md5:'+v,'demand')
qutids={'qutnoise':'8342a090-89e7-4402-961e-1851da11e1aa','qutnoisecafe':'9b0f10ed-e3f5-40e7-b503-73c2943abfb1','qutnoisecar':'7412452a-92e9-4612-9d9a-6b00f167dc15','qutnoisehome':'35cd737a-e6ad-4173-9aee-a1768e864532','qutnoisereverb':'164d38a5-c08e-4e20-8272-793534eb10c7','qutnoisestreet':'10eeceae-9f0c-4556-b33a-dcf35c4f4db9'}
for k,v in qutids.items():
 add(k,'https://data.researchdatafinder.qut.edu.au/dataset/a0eed5af-abd8-441b-b14a-8e064bc3d732/resource/'+v+'/download/'+k+'.zip',k+'.zip',None,'qut_noise')
for k,v in [('blur','2d8e81fdd8e07fef67b9334fa635e45c'),('digital','89157860d7b10d5797849337ca2e5c03'),('noise','e80562d7f6c3f8834afb1ecf27252745'),('weather','33ffea4db4d93fe4a428c40a6ce0c25d')]:
 add('imagenetc_'+k,'https://zenodo.org/records/2235448/files/'+k+'.tar?download=1','imagenetc_'+k+'.tar','md5:'+v,'imagenetc')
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
