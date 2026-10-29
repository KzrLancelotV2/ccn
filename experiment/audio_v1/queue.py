"""Finite GPU0-only queue with source, port and corruption gates."""
import os, sys, subprocess, time, json, traceback, fcntl
from audio_v1.common import *

def run():
    MAN.mkdir(parents=True,exist_ok=True)
    if (MAN/'FULL_SWEEP_HOLD.json').exists():
        raise RuntimeError('Full audio sweep held by user for pilot-first evaluation; explicit resume required.')
    lock=(MAN/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0','GPU0 binding required'
    logs=ROOT/'logs/audio_v1';logs.mkdir(parents=True,exist_ok=True)
    status={'pid':os.getpid(),'gpu':0,'status':'running','completed':[],'protocol_sha256':digest(HERE/'protocol.json')}
    def step(stage,dataset,fold):
        name=job_name(dataset,fold);status.update(stage=stage,job=name,updated=time.time());atomic_json(MAN/'queue.json',status)
        with (logs/f'{name}_{stage}.log').open('a') as out:
            subprocess.run([sys.executable,'-u','-m',f'audio_v1.{stage}','--dataset',dataset,'--fold',str(fold)],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True)
        status['completed'].append([stage,name]);atomic_json(MAN/'queue.json',status)
    try:
        for ds,fold in job_list():step('source',ds,fold)
        if not (MAN/'PIPELINE_READY.json').exists():
            status.update(status='blocked',reason='Source training finished; method/corruption pipeline release gate not present. No target run launched.');atomic_json(MAN/'queue.json',status);return
        for ds,fold in job_list():step('prepare',ds,fold)
        for ds,fold in job_list():step('validate',ds,fold)
        for ds,fold in job_list():step('benchmark',ds,fold)
        subprocess.run([sys.executable,'-m','audio_v1.report'],cwd=ROOT,check=True)
        status.update(status='complete',stage='complete',updated=time.time());atomic_json(MAN/'queue.json',status)
    except Exception:
        status.update(status='failed',error=traceback.format_exc(),updated=time.time());atomic_json(MAN/'queue.json',status);raise

if __name__=='__main__':run()
