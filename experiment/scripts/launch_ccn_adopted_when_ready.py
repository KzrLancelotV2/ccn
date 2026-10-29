"""Durable launch dependency: finish small artifact transfer, then validate and run."""
import os,json,time,hashlib,zipfile,subprocess,fcntl,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1];M=R/'reference/ccn_final_output_v1';PY=str(R/'.venv/bin/python')
lock=(R/'logs/ccn_adopted_launch.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
STATE=R/'manifests/ccn_adopted_launch.json';expected=[1500000]*7+[982859]
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def state(status,**kw):
 obj=dict(status=status,pid=os.getpid(),updated_utc=now(),primary='final_output_calibration_v1',priority_order=['primary_full_cifar','ablations_and_attribution','resume_remaining_baselines'],**kw)
 tmp=STATE.with_suffix('.pending.json');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(STATE)
try:
 while True:
  parts=[R/'reference'/f'adopted_ccn_package.zip.part{i:03d}' for i in range(8)]
  received=[p.stat().st_size if p.exists() else 0 for p in parts]
  ready=R/'reference/ccn_adopted_transfer_READY.json'
  state('scheduled_waiting_for_artifact_transfer',received_bytes=sum(received),expected_bytes=sum(expected))
  if received==expected and ready.exists():break
  time.sleep(10)
 completion=json.loads(ready.read_text())
 for rel,h in completion['scripts_sha256'].items():assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==h,rel
 archive=R/'reference/adopted_ccn_package.zip'
 if not archive.exists():
  with archive.with_suffix('.pending.zip').open('wb') as out:
   for p in parts:
    with p.open('rb') as f:out.write(f.read())
  archive.with_suffix('.pending.zip').replace(archive)
 assert hashlib.sha256(archive.read_bytes()).hexdigest()=='397ba533afd4cef46cc22ae627b726531e6d1a36dd2554e51047f31b41671a9c'
 state('setting_up_frozen_package')
 subprocess.run([PY,'scripts/setup_ccn_adopted.py'],cwd=R,check=True)
 extra=R/'reference/adopted_ccn_attribution.zip';assert hashlib.sha256(extra.read_bytes()).hexdigest()==completion['attribution_zip_sha256']
 with zipfile.ZipFile(extra) as z:
  for n in z.namelist():
   p=M/n;assert p.resolve().is_relative_to(M.resolve());data=z.read(n)
   if p.exists():assert p.read_bytes()==data
   else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
 state('starting_priority_queue')
 with (R/'logs/ccn_final_output_v1/queue.log').open('a') as f:
  proc=subprocess.Popen([PY,'-u','scripts/ccn_adopted_queue.py'],cwd=R,stdout=f,stderr=f,start_new_session=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0'})
 state('queue_started',queue_pid=proc.pid,queue_status=str(R/'manifests/ccn_final_output_queue.json'))
except BaseException as e:state('needs_attention',error=repr(e));raise
