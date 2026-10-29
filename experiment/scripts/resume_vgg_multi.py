"""Scheduling-only restart: account for utilization sampling lag after preparation.

Preserve the frozen scientific package and every completed result. Stop only the
verified VGG launch/worker processes, then run its unchanged finite queue.
"""
import os,sys,time,signal,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from vgg_backbone_v1 import queue as q
from vgg_backbone_v1.common import OUT,atomic,now,sha

def args(pid):
    p=Path('/proc')/str(pid)
    try:
        if (p/'stat').read_text().rsplit(')',1)[1].split()[0]=='Z':return []
        return (p/'cmdline').read_bytes().split(b'\0')
    except OSError:return []

def idle():
    # nvidia-smi utilization may describe a just-finished preparation kernel.
    # Wait briefly for that sample to expire rather than permanently drop a GPU.
    time.sleep(5)
    return original_available()

def command(module,*a,**kw):
    if module=='vgg_backbone_v1.backbone' and a==('--prepare',):
        from vgg_backbone_v1.backbone import check_source
        check_source()
        return
    return original_command(module,*a,**kw)

def main():
    q.identity()
    owner=json.loads((OUT/'queue_owner.json').read_text())
    processes=[(owner['pid'],b'vgg_backbone_v1.launch')]
    for path in OUT.glob('worker_*.json'):
        row=json.loads(path.read_text());processes.append((row['pid'],b'vgg_backbone_v1.backbone'))
    checked=[]
    for pid,module in processes:
        a=args(pid)
        if not a:continue
        assert module in a,(pid,a)
        checked.append(pid)
    atomic(OUT/'scheduling_restart.json',dict(reason='Transient utilization sampling excluded recently released preparation GPUs; add a five-second cooldown before idle checks.',pids=checked,script_sha256=sha(__file__),created_utc=now(),scientific_code_changed=False))
    # Parent first prevents it interpreting a deliberate worker stop as failure.
    for pid in checked:os.kill(pid,signal.SIGTERM)
    until=time.monotonic()+60
    while any(args(pid) for pid in checked):
        assert time.monotonic()<until,'Prior VGG processes did not exit'
        time.sleep(1)
    q.available_gpus=idle
    q.command=command
    q.main()

original_available=q.available_gpus
original_command=q.command
if __name__=='__main__':main()
