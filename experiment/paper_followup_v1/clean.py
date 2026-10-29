"""Independent official Tiny validation cohort; no disputed clean/test pairing."""
import argparse,gc,json
import numpy as np
import torch
from .common import *
from tiny_v1 import common as tc
from tiny_v1.prepare import decode
from tiny_v1.ports import build,call
from src.vision_study import stream_indices

def prepare():
    identity();tc.frozen();setup();folder=OUT/'clean';folder.mkdir(exist_ok=True)
    meta=tc.OUT/'released_checkpoint_parity.json';audit=json.loads(meta.read_text());raw=tc.OUT/'released_checkpoint_parity.npz'
    assert audit['passed'] and audit['prediction_mismatches']==0 and audit['examples']==10000
    assert audit['raw_sha256']==sha(raw) and audit['checkpoint_sha256']==sha(tc.CKPT)
    with np.load(raw,allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    names=a['filenames'].tolist();assert len(set(names))==10000
    ann=tc.CLEAN/'val/val_annotations.txt';labels_by_name=dict(line.split('\t')[:2] for line in ann.read_text().splitlines())
    classes=tc.inventory()['classes'];assert len(classes)==200 and len(set(classes))==200
    mapping={n:i for i,n in enumerate(classes)}
    assert set(names)==set(labels_by_name)
    labels=np.asarray([mapping[labels_by_name[n]] for n in names]);np.testing.assert_array_equal(labels,a['labels'])
    assert np.array_equal(np.bincount(labels),np.full(200,50))
    manifest=folder/'cohort.json';cache=folder/'official_val.npy'
    if manifest.exists():
        old=json.loads(manifest.read_text());assert old['fingerprint']==identity()
        assert old['cache_sha256']==sha(cache) and old['parity_raw_sha256']==sha(raw)
    else:
        tmp=cache.with_suffix('.pending.npy');images=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(10000,64,64,3))
        file_hashes={}
        for i,n in enumerate(names):
            f=tc.CLEAN/'val/images'/n;images[i]=decode(f);file_hashes[n]=sha(f)
        images.flush();del images;tmp.replace(cache)
        npz(folder/'labels_and_source.npz',labels=labels,source=a['ported'],filenames=a['filenames'])
        atomic(manifest,dict(fingerprint=identity(),cohort='official labeled validation, independent of Tiny-C test images',
            examples=10000,classes=classes,annotations_sha256=sha(ann),image_sha256=file_hashes,
            cache_sha256=sha(cache),labels_source_sha256=sha(folder/'labels_and_source.npz'),parity_raw_sha256=sha(raw),parity_metadata_sha256=sha(meta),
            source_prediction_accuracy=float((a['ported']==labels).mean()),checkpoint_sha256=sha(tc.CKPT),
            decoded_with='Unchanged tiny_v1.prepare.decode',decoder_sha256=sha(ROOT/'tiny_v1/prepare.py'),created_utc=now()))
    data=tc.Images(cache,labels);net=tc.model()
    with torch.no_grad():
        for ids in [np.arange(64),np.arange(9984,10000)]:
            x=torch.stack([data[int(i)][0] for i in ids]).cuda();pred=net(x).argmax(-1).cpu().numpy()
            np.testing.assert_array_equal(pred,a['ported'][ids])
    atomic(folder/'COHORT_VALIDATED.json',dict(passed=True,cohort_sha256=sha(manifest),fingerprint=identity(),
         source_prediction_replay=80,source_full_predictions_reused=10000,clean_test_pairing_claim=False,checked_utc=now()))

def run(j):
    fingerprint=identity();path=path_for('clean',j)
    if path.exists():return verify(path,fingerprint)
    meta=json.loads((OUT/'clean/cohort.json').read_text());gate=json.loads((OUT/'clean/COHORT_VALIDATED.json').read_text())
    assert gate['passed'] and gate['fingerprint']==fingerprint and gate['cohort_sha256']==sha(OUT/'clean/cohort.json')
    assert meta['labels_source_sha256']==sha(OUT/'clean/labels_and_source.npz')
    with np.load(OUT/'clean/labels_and_source.npz',allow_pickle=False) as a:y=a['labels'].copy();source=a['source'].copy()
    ids=stream_indices(y,np.arange(len(y)),j['regime'],j['seed']);data=tc.Images(OUT/'clean/official_val.npy',y)
    sizes=np.asarray([min(64,len(ids)-at) for at in range(0,len(ids),64)])
    arrays=dict(indices=ids,labels=y[ids],batch_sizes=sizes)
    if j['method']=='source':arrays['native']=source[ids]
    else:
        tc.seed(j['seed']);p=build(j['method']);tc.seed(j['seed']);values={};priors=[]
        for x,unused in tc.loader(data,ids):
            out=call(p,x.cuda(non_blocking=True))
            for name,z in out.items():
                assert torch.isfinite(z).all();values.setdefault(name,[]).append(z.argmax(-1).cpu().numpy())
            if j['method']=='ccn':priors.append(p.last_prior.cpu().numpy())
        arrays.update({n:np.concatenate(parts) for n,parts in values.items()})
        if priors:arrays['internal_priors']=np.stack(priors)
        del p;gc.collect();torch.cuda.empty_cache()
    return save_result('clean',j,arrays,dict(cohort_sha256=sha(OUT/'clean/cohort.json'),
        independent_clean_cohort=True,source_predictions_reused=j['method']=='source'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--jobs');a=ap.parse_args();setup()
    if a.prepare:prepare();return
    for j in json.loads(Path(a.jobs).read_text()):
        preflight_hold();r=run(j);print(json.dumps(dict(job=j,metrics=r['metrics'])),flush=True)
if __name__=='__main__':main()
