import concurrent.futures,json,pathlib,subprocess,datetime
ROOT=pathlib.Path('/liuyunfan/kasra/ccn-vision-audio')
repos=[('tent','DequanWang/tent','e9e926a668d85244c66a6d5c006efbd2b82e83e8'),('EATA','mr-eggplant/EATA','f739b3668cc7617e9b9f1979c1a358497a3472c3'),('TRIBE','Gorilla-Lab-SCUT/TRIBE','3fbd52242d870553966d13ddadeec7a8316661c8'),('unmixtns','devavratTomar/unmixtns','8245340e711835c1d5738d36656ec003c9bd5d65'),('pytorch-cifar-models','chenyaofo/pytorch-cifar-models',None),('PANNs','qiuqiangkong/audioset_tagging_cnn',None),('DHAuDS','Andy-Shao/DHAuDS',None)]
def fetch(item):
 name,repo,commit=item; dest=ROOT/'third_party'/name; url='https://github.com/'+repo+'.git'
 record={'name':name,'url':url,'requested_commit':commit}
 try:
  with (ROOT/'logs'/('source_'+name+'.log')).open('a') as log:
   if not dest.exists():
    if commit:
     subprocess.run(['git','init',str(dest)],check=True,stdout=log,stderr=log)
     subprocess.run(['git','-C',str(dest),'remote','add','origin',url],check=True,stdout=log,stderr=log)
     subprocess.run(['git','-C',str(dest),'fetch','--depth','1','origin',commit],check=True,stdout=log,stderr=log,timeout=600)
     subprocess.run(['git','-C',str(dest),'checkout','--detach','FETCH_HEAD'],check=True,stdout=log,stderr=log)
    else:subprocess.run(['git','clone','--depth','1',url,str(dest)],check=True,stdout=log,stderr=log,timeout=600)
   actual=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
   if commit and actual!=commit:raise ValueError('Existing commit mismatch')
   record.update(status='ready',commit=actual)
 except Exception as e:record.update(status='failed',error=str(e))
 record['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
 (ROOT/'manifests'/('source_'+name+'.json')).write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
 return record
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:result=list(pool.map(fetch,repos))
(ROOT/'manifests/sources.json').write_text(json.dumps(result,indent=2))
