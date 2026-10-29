import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from note_paper_v1.common import now, sha, ahash, atomic, save_npz, setup, seed, metrics, profile
from note_paper_v1.common import jobs as note_jobs
from note_paper_v1.data import ordered, rgb, Source

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(__file__).resolve().parent
OUT = ROOT/'results/dart_v1'
LOG = ROOT/'logs/dart_v1'
METHODS = ['dart']
PROFILES = ['cifar10_resnet20', 'cifar100_resnet20', 'tiny_resnet18', 'cifar10_vgg16_bn']
CFG = json.loads((PKG/'protocol.json').read_text())


def jobs():
    base = note_jobs()
    base += [dict(phase='prior_transition', profile=d+'_resnet20', corruption=c, severity=5,
                  regime='prior_80_20_80', seed=s)
             for d in ['cifar10', 'cifar100'] for c in ['gaussian_noise', 'fog'] for s in [101,202,303]]
    result = [dict(j, method=m) for j in base for m in METHODS]
    assert len(result) == 2200
    assert len({key(j) for j in result}) == 2200
    return result


def key(j):
    return '__'.join(str(j[k]) for k in sorted(j))


def directory(j):
    return OUT/'conditions'/key(j)


def hold():
    assert not (OUT/'USER_HOLD.json').exists(), 'User hold'


def identity(check=True):
    p = OUT/'FROZEN.json'
    if check:
        for rel, h in json.loads(p.read_text())['files'].items():
            assert sha(ROOT/rel) == h, ('Frozen dependency changed', rel)
    return sha(p)


def segment_names(j):
    if j['phase'] == 'transition':
        cs = ['gaussian_noise','defocus_blur','fog','jpeg_compression']
        if j['direction'] == 'reverse': cs.reverse()
        return ['clean']+cs+['clean']
    return [j['corruption']]


@lru_cache(maxsize=1)
def controls():
    return json.loads((OUT/'reference_index.json').read_text())


def stream_key(j, corruption=None):
    j = {k:v for k,v in j.items() if k != 'method'}
    if j['phase'] == 'transition':
        c = corruption
        j = dict(phase='main',profile=j['profile'],corruption=c,
                 severity=0 if c=='clean' else 5,regime=j['regime'],seed=j['seed'])
    return key(j)


def get_stream(j, c):
    if j['phase'] == 'prior_transition':
        from prior_transition_v1.common import stream
        st = stream(profile(j['profile'])['dataset'],j['seed'])
        images, y, _ = ordered(j['profile'],c,5,'shuffled',j['seed'])
        ids = st['indices']
        assert np.array_equal(y[ids],st['labels'])
        return images,y,ids
    v = 0 if c=='clean' else 5 if j['phase']=='transition' else j['severity']
    images,y,ids = ordered(j['profile'],c,v,j['regime'],j['seed'])
    assert ahash(ids) == controls()[stream_key(j,c)]['stream_sha256']
    return images,y,ids


def verify(j, fp):
    m = json.loads((directory(j)/'summary.json').read_text())
    assert m['complete'] and m['job']==j and m['fingerprint']==fp
    folder=OUT/'source_refiners'/j['profile']
    assert sha(folder/'COMPLETE.json')==m['source_refiner_manifest_sha256']
    sm=json.loads((folder/'COMPLETE.json').read_text())
    assert sm['fingerprint']==fp and sha(folder/'refiner.pt')==sm['checkpoint_sha256']
    p = Path(m['raw_path'])
    assert sha(p)==m['raw_sha256']
    classes = profile(j['profile'])['classes']
    with np.load(p,allow_pickle=False) as z:
        for i,s in enumerate(m['segments']):
            prefix = '' if m.get('reused_pilot') else f'{i}_'
            labels,ids = z[prefix+'labels'],z[prefix+'indices']
            pred,logits = z[prefix+'predictions'],z[prefix+'logits']
            assert len(labels)==s['samples'] and logits.shape==(len(labels),classes)
            assert ahash(ids)==s['stream_sha256'] and ahash(labels)==s['labels_sha256']
            assert len(np.unique(ids))==len(ids) and np.all((labels>=0)&(labels<classes))
            assert np.isfinite(logits).all() and np.array_equal(pred,logits.argmax(1))
            for n,v in metrics(pred,labels).items(): assert abs(v-s['metrics'][n])<1e-12
            assert np.isfinite(z[prefix+'losses']).all()
            if not m.get('reused_pilot'):
                trace=z[prefix+'trace']; assert trace.shape==((len(labels)+63)//64,classes)
                assert np.isfinite(trace).all()
                if j['method']=='dart': np.testing.assert_allclose(trace.sum(1),1,atol=1e-5)
                else: assert np.all((trace>=0)&(trace<=100))
            if j['phase']!='prior_transition':
                assert s['stream_sha256']==controls()[stream_key(j,s['corruption'])]['stream_sha256']
            if j['phase'] in ['transition','prior_transition']:
                reset = z[prefix+'reset_predictions']
                for n,v in metrics(reset,labels).items(): assert abs(v-s['reset_metrics'][n])<1e-12
                if i==0: assert np.array_equal(pred,reset)
    return m
