import collections
from .common import *
from .prepare import prepare
from .runner import reset_job

def main():
    fp=prepare();js=jobs();keys={key(j) for j in js}
    counts=collections.Counter(j['phase'] for j in js)
    assert counts==dict(main=2148,correlation=16,transition=24,prior_transition=12)
    for j in js:
        if j['phase']=='transition':assert all(key(reset_job(j,c)) in keys for c in segment_names(j))
        elif j['phase']!='prior_transition':assert stream_key(j) in controls()
    atomic(OUT/'CPU_PREFLIGHT.json',dict(passed=True,fingerprint=fp,jobs=len(js),phase_counts=dict(counts),
        reused_control_stream_identities=True,transition_reset_dependencies_present=True,completed_utc=now()))
    print((OUT/'CPU_PREFLIGHT.json').read_text(),flush=True)

if __name__=='__main__':main()
