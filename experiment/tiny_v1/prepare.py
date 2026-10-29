"""Source-only preparation. No target accuracies are calculated here."""
import argparse,json,time,concurrent.futures
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from src.normalization import collect_moments
from src.baselines import calibrate_fisher
from src.vision_study import stream_indices
from .common import *

def decode(path):
    with Image.open(path) as im: a=np.asarray(im.convert('RGB'))
    assert a.shape==(64,64,3),(path,a.shape)
    return a

def cache_images(name,paths):
    CACHE.mkdir(parents=True,exist_ok=True)
    path=CACHE/(name+'.npy');meta=CACHE/(name+'.json')
    if meta.exists():
        row=json.loads(meta.read_text());assert row['count']==len(paths) and row['sha256']==sha(path)
        return row
    temp=path.with_suffix('.pending.npy')
    a=np.lib.format.open_memmap(temp,mode='w+',dtype=np.uint8,shape=(len(paths),64,64,3))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0,len(paths),1024):
            for i,im in enumerate(pool.map(decode,paths[start:start+1024]),start): a[i]=im
    a.flush();del a;temp.replace(path)
    row=dict(count=len(paths),sha256=sha(path),shape=[len(paths),64,64,3],dtype='uint8')
    atomic(meta,row);return row

def prepare_data():
    stage('inventory_and_image_cache')
    assert json.loads((ROOT/'manifests/tiny_downloads_complete.json').read_text())['complete']
    for name,expected in [('tiny_imagenet',CFG['clean_sha256']),('tiny_imagenetc',CFG['corruption_sha256'])]:
        asset=json.loads((ROOT/'manifests'/('asset_'+name+'.json')).read_text())
        assert asset['status']=='ready' and asset['checksum_verified'] and asset['sha256']==expected
        assert sha(ROOT/'downloads'/asset['filename'])==expected
    classes=sorted((CLEAN/'wnids.txt').read_text().splitlines());assert len(classes)==200
    # Inspect filenames/labels only, never checkpoint predictions, in target data.
    canonical=[]
    for label,c in enumerate(classes):
        files=sorted((CORR/'gaussian_noise/1'/c).glob('*.JPEG'));assert len(files)==50
        canonical.extend((p.name,label) for p in files)
    assert len(set(n for n,_ in canonical))==10000
    assert set(n for n,_ in canonical)==set(p.name for p in (CLEAN/'test/images').glob('*.JPEG'))
    train_paths=[];train_labels=[]
    for label,c in enumerate(classes):
        paths=sorted((CLEAN/'train'/c/'images').glob('*.JPEG'));assert len(paths)==500
        train_paths.extend(paths);train_labels.extend([label]*len(paths))
    specs=[('train',train_paths),('clean_0',[CLEAN/'test/images'/n for n,y in canonical])]
    for corruption in CFG['corruptions']:
        for severity in CFG['evaluation']['severities']:
            folder=CORR/corruption/str(severity)
            assert sorted(p.name for p in folder.iterdir() if p.is_dir())==classes
            actual=[(p.name,label) for label,c in enumerate(classes) for p in sorted((folder/c).glob('*.JPEG'))]
            assert actual==canonical,(corruption,severity,'identity or label mismatch')
            specs.append((f'{corruption}_{severity}',[folder/classes[y]/n for n,y in canonical]))
    inv=dict(classes=classes,train_paths=[str(p.relative_to(CLEAN)) for p in train_paths],train_labels=train_labels,
             test_filenames=[n for n,y in canonical],test_labels=[y for n,y in canonical],
             clean_identity_source='test/images, NOT val/images',label_source='Released Tiny-C class directories; all 75 sets agree',
             protocol_sha256=protocol_sha(),train_examples=100000,test_examples=10000)
    if (OUT/'inventory.json').exists(): assert json.loads((OUT/'inventory.json').read_text())==inv
    else: atomic(OUT/'inventory.json',inv)
    cache={}
    for name,paths in specs:
        cache[name]=cache_images(name,paths)
        stage('inventory_and_image_cache',completed=len(cache),total=len(specs),last=name)
    atomic(OUT/'cache_manifest.json',cache)
    stage('inventory_complete',folders_verified=75,clean_test_pairs=10000)

def source_splits():
    path=CAL/'splits.json'
    if path.exists():
        row=json.loads(path.read_text());assert row['protocol_sha256']==protocol_sha();return row
    y=np.asarray(inventory()['train_labels']);r=np.random.default_rng(1701);s=np.random.default_rng(241024)
    groups={k:[] for k in ('moments','fit','check','fisher')}
    for c in range(200):
        ids=r.permutation(np.flatnonzero(y==c));m=ids[:200];remaining=s.permutation(ids[200:])
        groups['moments'].extend(m.tolist());groups['fit'].extend(remaining[:100].tolist());groups['check'].extend(remaining[100:150].tolist());groups['fisher'].extend(m[:10].tolist())
    assert not(set(groups['moments'])&set(groups['fit']) or set(groups['moments'])&set(groups['check']) or set(groups['fit'])&set(groups['check']))
    row=dict(protocol_sha256=protocol_sha(),**groups);atomic(path,row);return row

@torch.no_grad()
def temperature_logits(which,ids,data):
    from .ports import Warmup
    y=np.asarray(data.targets);outputs=[];labels=[]
    for vi,view in enumerate(CFG['source']['temperature_views']):
        for ri,regime in enumerate(CFG['source']['temperature_regimes']):
            path=CAL/f'temperature_{which}_{view}_{regime}.npz'
            if path.exists():
                with np.load(path) as a: outputs.append(a['logits']);labels.append(a['labels'])
                continue
            w=Warmup();order=stream_indices(y,np.asarray(ids),regime,241024)
            gen=torch.Generator(device='cuda:0').manual_seed(241024+vi*17+ri);zs=[];ys=[]
            for images,target in loader(data,order,batch_size=512):
                images=images.to('cuda:0')
                if view=='noise_0.05': images=(images+.05*torch.randn(images.shape,device='cuda:0',generator=gen)).clamp(0,1)
                elif view=='blur_3': images=F.avg_pool2d(F.pad(images,(1,1,1,1),mode='reflect'),3,stride=1)
                for at in range(0,len(images),64):
                    small=images[at:at+64];z=w.predict(small);zs.append(z.cpu().numpy());ys.append(target[at:at+64].numpy());w.update(small,z)
            z=np.concatenate(zs);lab=np.concatenate(ys);assert np.array_equal(lab,y[order])
            save_npz(path,logits=z,labels=lab,indices=order);outputs.append(z);labels.append(lab)
            del w;torch.cuda.empty_cache();stage('temperature_source_logits',split=which,view=view,regime=regime)
    return torch.from_numpy(np.concatenate(outputs)).double(),torch.from_numpy(np.concatenate(labels)).long()

def prepare_source():
    data=source_data();splits=source_splits()
    if not (CAL/'moments.pt').exists():
        stage('source_moments',images=len(splits['moments']))
        net=model();moments=collect_moments(net,loader(data,splits['moments']),200,'cuda:0');source_save('moments',moments=moments)
        del net;torch.cuda.empty_cache()
    source_load('moments')
    if not (CAL/'temperature.pt').exists():
        stage('source_temperature',fit_images=20000,check_images=10000)
        fit,y=temperature_logits('fit',splits['fit'],data);check,cy=temperature_logits('check',splits['check'],data)
        def objective(logt): return float(F.cross_entropy(fit/np.exp(logt),y))
        opt=minimize_scalar(objective,bounds=np.log([.25,4.]),method='bounded',options={'xatol':1e-6});assert opt.success
        t=float(np.exp(opt.x));row=dict(temperature=t,fit_nll_before=objective(0),fit_nll_after=objective(np.log(t)),check_nll_before=float(F.cross_entropy(check,cy)),check_nll_after=float(F.cross_entropy(check/t,cy)),fitted_utc=now())
        source_save('temperature',**row);atomic(CAL/'temperature.json',row)
    source_load('temperature')
    if not (CAL/'fisher.pt').exists():
        stage('source_fisher',images=2000)
        net=model();fishers=calibrate_fisher(net,loader(data,splits['fisher']));fishers={n:[v.cpu() for v in pair] for n,pair in fishers.items()};source_save('fisher',fishers=fishers)
        del net;torch.cuda.empty_cache()
    source_load('fisher');stage('source_preparation_complete',temperature=source_load('temperature')['temperature'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['data','source']);a=p.parse_args();setup()
    prepare_data() if a.phase=='data' else prepare_source()
