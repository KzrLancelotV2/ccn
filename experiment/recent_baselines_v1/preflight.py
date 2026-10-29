"""Check matrix, dependency coverage, and clean stream identity without a GPU."""
import collections
import csv
from .common import *
from .runner import reset_job


def main():
    js=jobs();keys={key(j) for j in js}
    counts=collections.Counter(j['phase'] for j in js)
    assert counts==dict(main=4296,correlation=32,transition=48,prior_transition=24)
    reusable=[j for j in js if j['phase']=='main' and j['profile']=='cifar10_resnet20' and j['seed']==101 and j['severity'] in [0,5]]
    assert len(reusable)==96
    for j in js:
        if j['phase']=='transition':assert all(key(reset_job(j,c)) in keys for c in segment_names(j))
    from .prepare import prepare
    fp=prepare()
    for name in PROFILES:
        for regime in (['shuffled','class_sorted'] if name=='cifar10_vgg16_bn' else ['shuffled','class_sorted','moderate']):
            for s in [101,202,303]:
                j=dict(phase='main',profile=name,corruption='clean',severity=0,regime=regime,seed=s,method='latta')
                images,y,ids=get_stream(j,'clean');assert len(np.unique(ids))==len(ids)
    atomic(OUT/'CPU_PREFLIGHT.json',dict(passed=True,fingerprint=fp,jobs=4400,phase_counts=dict(counts),pilot_reuse_candidates=96,
        exact_clean_streams_for_all_profiles=True,transition_reset_dependencies_present=True,completed_utc=now()))
    print((OUT/'CPU_PREFLIGHT.json').read_text(),flush=True)


if __name__=='__main__':main()
