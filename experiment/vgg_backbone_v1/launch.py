"""Validate the new VGG asset and CPU integration before starting the finite queue."""
import fcntl,subprocess,sys,traceback
from .common import *

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        if not (OUT/'FROZEN.json').exists():
            for module in ['vgg_backbone_v1.asset','vgg_backbone_v1.tests']:
                subprocess.run([sys.executable,'-u','-m',module],cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1'},check=True)
            atomic(OUT/'CPU_VALIDATED.json',dict(passed=True,checked_utc=now(),test_source_sha256=sha(PKG/'tests.py')))
        from .queue import main as queue
        queue()
    except Exception as e:
        atomic(OUT/'LAUNCH_FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),failed_utc=now()));raise
if __name__=='__main__':main()
