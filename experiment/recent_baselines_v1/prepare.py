"""Freeze complete finite matrix, controls, dependencies and reuse provenance."""
import csv
import subprocess
from .common import *


def prepare():
    OUT.mkdir(parents=True,exist_ok=True); LOG.mkdir(parents=True,exist_ok=True)
    if (OUT/'FROZEN.json').exists(): return identity()
    assert not list((OUT/'conditions').glob('*/summary.json'))
    nc=ROOT/'results/note_paper_v1'
    complete=json.loads((nc/'COMPLETE.json').read_text())
    assert complete['complete'] and sha(nc/'per_condition.csv')==complete['per_condition_sha256']
    index={}
    for r in csv.DictReader((nc/'per_condition.csv').open()):
        if r['method']!='note': continue
        j={k:int(r[k]) if k in ['severity','seed'] else r[k] for k in ['phase','profile','corruption','severity','regime','seed']}
        index[key(j)]=dict(stream_sha256=r['stream_sha256'])
    assert len(index)==2164
    ref=ROOT/'results/paper_followup_v1/supplement/cifar_native_per_condition.csv'
    assert sha(ref)=='2d9489362a319a5c8abeb3586abe8fb531aec0edace07d97eb856bf830740a48'
    for r in csv.DictReader(ref.open()):
        if r['method']!='ccn_current_native' or r['architecture']!='resnet20': continue
        j=dict(phase='main',profile=r['dataset']+'_resnet20',corruption=r['corruption'],severity=0 if r['corruption']=='clean' else int(r['severity']),regime=r['regime'],seed=int(r['seed']))
        item=index[key(j)]; assert item['stream_sha256']==r['stream_sha256']
        item.update(ccn_accuracy=float(r['accuracy']),ccn_balanced_accuracy=float(r['balanced_accuracy']),ccn_evidence=r['evidence'],ccn_evidence_sha256=r['evidence_sha256'])
    for j in jobs():
        if j['method']!='latta' or j['phase']!='main' or profile(j['profile'])['architecture']=='resnet20':continue
        c,r,s=j['corruption'],j['regime'],j['seed']
        if j['profile']=='tiny_resnet18':
            folder=ROOT/'results/paper_followup_v1/clean/conditions' if c=='clean' else ROOT/'results/tiny_v1/conditions'
            stem=f'ccn__{r}__{s}' if c=='clean' else f'ccn__{c}__{j["severity"]}__{r}__{s}'
            path=folder/stem/'summary.json'; m=json.loads(path.read_text()); values=m['metrics']['native']
        elif c!='clean':
            path=ROOT/'results/vgg_backbone_v1/backbone/conditions'/f'{c}__ccn_bundle__{r}__{s}__5'/'summary.json'
            m=json.loads(path.read_text());values=m['metrics']['ccn']
        else: continue
        assert m['complete']
        index[stream_key(j)].update(ccn_accuracy=values['accuracy'],ccn_balanced_accuracy=values['balanced_accuracy'],ccn_evidence=str(path),ccn_evidence_sha256=sha(path))
    atomic(OUT/'reference_index.json',index)
    atomic(OUT/'matrix.json',jobs())
    paths=[*PKG.glob('*.py'),PKG/'protocol.json',OUT/'reference_index.json',OUT/'matrix.json',ref,nc/'COMPLETE.json',nc/'per_condition.csv']
    for pkg in ['latta_cifar10_v1','gfret_cifar10_v1','note_paper_v1','tiny_v1','vgg_backbone_v1','cifar_focused_v1','prior_transition_v1']:
        paths += list((ROOT/pkg).glob('*.py'))+[ROOT/pkg/'protocol.json']
    paths += list((ROOT/'src').glob('*.py'))
    for repo, commit in CFG['author_commits'].items():
        d=ROOT/'third_party'/repo
        assert subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()==commit
        assert not subprocess.check_output(['git','-C',str(d),'diff','--name-only'],text=True).strip()
    paths += [ROOT/'third_party/FRET/FRET'/n for n in ['adapt_algorithm.py','unsupervise_adapt_corrupted.py']]
    paths += [ROOT/'third_party/LATTA/classification'/n for n in ['methods/base.py','methods/experiments/tent_la_apx.py','utils/losses.py','utils/registry.py']]
    paths += [ROOT/'third_party/pytorch-cifar-models/pytorch_cifar_models'/n for n in ['resnet.py','vgg.py']]
    for ds in ['cifar10','cifar100']:
        p=ROOT/'manifests'/f'asset_{ds}_resnet20.json';paths+=[p,ROOT/'checkpoints'/json.loads(p.read_text())['filename']]
    paths += [ROOT/'checkpoints'/n for n in ['ckpt-TinyImagenet200-ResNet18.pth','cifar10_vgg16_bn-6ee7ea24.pt']]
    paths += [ROOT/p for p in ['results/vgg_backbone_v1/model_asset.json','results/tiny_v1/inventory.json','results/tiny_v1/cache_manifest.json','results/paper_followup_v1/clean/cohort.json']]
    paths += list((ROOT/'results/prior_transition_v1/streams').glob('*.npz'))
    for method in METHODS:
        paths += [ROOT/f'results/{method}_cifar10_v1'/n for n in ['FROZEN.json','COMPLETE.json','VALIDATED.json']]
    # Freeze previously audited aggregate controls for final matched complete panels.
    paths += [ROOT/f'results/{n}' for n in ['tiny_v1/CORRUPTION_aggregate.json','paper_followup_v1/aggregate.json','vgg_backbone_v1/aggregate.json','eata_fisher_fix_v1/aggregate.json','note_paper_v1/aggregate.json']]
    paths=list(dict.fromkeys(paths));assert all(p.is_file() for p in paths)
    atomic(OUT/'FROZEN.json',dict(protocol=CFG,files={str(p.relative_to(ROOT)):sha(p) for p in paths},created_utc=now(),before_new_target_evaluation=True,
        controls_provenance='Hash-pinned previously raw-audited exports; no claim of newly recomputing every legacy prediction. New stream IDs checked against completed NOTE stream export.'))
    return identity()


def reuse_pilots(fp):
    for method in METHODS:
        gate=json.loads((OUT/'validation'/f'{method}__cifar10_resnet20.json').read_text())
        assert gate['passed'] and gate['pilot_interface_exact'] and gate['fingerprint']==fp
        folder=ROOT/f'results/{method}_cifar10_v1'
        cm=json.loads((folder/'COMPLETE.json').read_text())
        for n,h in cm['files'].items():assert sha(folder/n)==h
        imported=[]
        for j in jobs():
            if not (j['method']==method and j['profile']=='cifar10_resnet20' and j['phase']=='main' and j['seed']==101 and (j['severity']==5 or j['corruption']=='clean')):continue
            if (directory(j)/'summary.json').exists():verify(j,fp);continue
            old=dict(corruption=j['corruption'],severity=1 if j['corruption']=='clean' else 5,regime=j['regime'],seed=101)
            p=folder/'conditions'/'__'.join(str(old[k]) for k in ['corruption','severity','regime','seed'])
            m=json.loads((p/'summary.json').read_text());raw=p/'predictions.npz'
            assert m['complete'] and m['job']==old and m['fingerprint']==cm['fingerprint'] and sha(raw)==m['raw_sha256']
            _,labels,ids=get_stream(j,j['corruption'])
            with np.load(raw,allow_pickle=False) as z:
                assert np.array_equal(ids,z['indices']) and np.array_equal(labels[ids],z['labels'])
            seg={n:m[n] for n in ['samples','metrics','stream_sha256','labels_sha256']};seg['corruption']=j['corruption']
            r=dict(complete=True,job=j,fingerprint=fp,reused_pilot=True,raw_path=str(raw),raw_sha256=m['raw_sha256'],
                   segments=[seg],samples=m['samples'],pilot_summary=str(p/'summary.json'),pilot_summary_sha256=sha(p/'summary.json'),
                   device=m['device'],completed_utc=m['completed_utc'],imported_utc=now())
            atomic(directory(j)/'summary.json',r);verify(j,fp);imported.append(key(j))
        atomic(OUT/f'{method}_pilot_reuse.json',dict(fingerprint=fp,imported_this_session=imported,expected_reused=48,original_outputs_preserved=True,completed_utc=now()))


if __name__=='__main__': print(prepare(),flush=True)
