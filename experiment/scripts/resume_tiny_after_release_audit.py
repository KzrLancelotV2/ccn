"""Record a reviewed metadata-gate amendment, then launch the existing queue."""
import os, sys, json, pathlib, subprocess, datetime
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from tiny_v1.common import *

def main():
    archive=OUT/'release_metadata_amendment_20261025'
    old=json.loads((archive/'FROZEN.json').read_text())
    assert sha(OUT/'FROZEN.json')==sha(archive/'FROZEN.json')
    assert not list((OUT/'conditions').glob('*/summary.json'))
    for proc in Path('/proc').glob('[0-9]*'):
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        assert not any(x in args for x in (b'tiny_v1.queue',b'tiny_v1.benchmark',b'tiny_v1.train_ttn')),proc
    audit=json.loads((OUT/'released_checkpoint_parity.json').read_text())
    measured=json.loads((OUT/'released_validation.json').read_text())
    assert audit['passed'] and audit['prediction_mismatches']==0 and audit['examples']==10000
    assert audit['ported_accuracy']==audit['upstream_accuracy']==measured['accuracy']
    assert audit['preprocessing_exact'] and audit['labels_exact'] and not audit['settings_changed']
    assert audit['frozen_sha256']==sha(archive/'FROZEN.json')
    assert audit['raw_sha256']==sha(OUT/'released_checkpoint_parity.npz')
    assert old['protocol_sha256']==protocol_sha() and not measured['passed']
    current=code_hashes()
    changed={name for name in current if current[name]!=old['code'].get(name)}
    assert changed=={'tiny_v1/common.py','tiny_v1/validate.py','tiny_v1/report.py'},changed
    assert set(current)==set(old['code'])
    for name,d in old['source_artifacts'].items():assert sha(CAL/name)==d
    assert old['execution_layout']==json.loads((OUT/'execution_override.json').read_text())
    for gpu in (0,1):
        gate=json.loads((OUT/f'validation_gpu_{gpu}.json').read_text())
        assert all(c['passed'] for c in gate['checks'].values())
    disposition=dict(proceed_with_documented_metadata_discrepancy=True,created_utc=now(),
        user_direction='Resume and obtain results after investigating the checkpoint validation mismatch.',
        decision='Accept the independently reproduced released checkpoint; do not alter model settings to match historical metadata.',
        original_tolerance_passed=False,original_tolerance_pp=0.1,
        measured_accuracy=measured['accuracy'],upstream_accuracy=audit['upstream_accuracy'],metadata_accuracy=measured['reported_checkpoint_accuracy'],
        released_validation_sha256=sha(OUT/'released_validation.json'),parity_audit_sha256=sha(OUT/'released_checkpoint_parity.json'),
        original_frozen_sha256=sha(archive/'FROZEN.json'),scientific_settings_changed=False,target_benchmark_conditions_seen=0,
        limitation='The 0.15pp gap to historical checkpoint metadata is unexplained. Full upstream/port predictions and CPU preprocessing match. This is a disclosed post-freeze validation-policy amendment, not a pass of the original metadata tolerance.')
    atomic(OUT/'checkpoint_validation_disposition.json',disposition)
    revised={**old,'code':current,'checkpoint_validation_disposition_sha256':sha(OUT/'checkpoint_validation_disposition.json'),
        'validation_policy_amended_utc':now(),'original_frozen_sha256':sha(archive/'FROZEN.json'),
        'scientific_settings_unchanged_since_original_freeze':True}
    atomic(OUT/'FROZEN.json',revised);frozen()
    log=(ROOT/'logs/tiny_v1/queue.log').open('a')
    p=subprocess.Popen([sys.executable,'-u','-m','tiny_v1.queue'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0'})
    atomic(archive/'resumption.json',dict(queue_pid=p.pid,started_utc=now(),new_frozen_sha256=sha(OUT/'FROZEN.json'),gpus=[0,1],workers=4))
    print(json.dumps(dict(queue_pid=p.pid,recorded_amendment=True,gpus=[0,1],workers=4)),flush=True)

if __name__=='__main__':main()
