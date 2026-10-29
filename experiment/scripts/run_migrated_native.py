"""Resume frozen native study using audited local completion ledger.
Only scheduling/output bookkeeping changes; original algorithms and driver stay intact.
"""
import os,sys,json,hashlib,fcntl,difflib,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1];M=R/'reference/native_migration';H=M/'outputs/research'
lock=(M/'migration.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
ledger=json.loads((M/'migration_ledger.json').read_text());completed=ledger['completed']
original=H/'evaluate_native_gradient.py';source=original.read_text()
cfg=json.loads((H/'gradient_baselines_v2_config.json').read_text())
assert hashlib.sha256(original.read_bytes()).hexdigest()==cfg['implementation_sha256']['outputs/research/evaluate_native_gradient.py']
assert len(completed)==ledger['completed_count']
def local_complete(s):return s['key'] in completed
def completed_count(out):
 return len(set(completed)|{p.stem for p in out.glob('*.npz') if p.with_suffix('.json').exists()})
def import_completed():
 subprocess.run([str(R/'.venv/bin/python'),str(R/'scripts/import_migrated_native.py')],check=True,cwd=R)
changes=[
 ("saved=sum(p.with_suffix('.json').exists() for p in out.glob('*.npz'))","saved=completed_count(out)"),
 ("chunk=streams[offset:offset+config['stream_group_size']]","chunk=[s for s in streams[offset:offset+config['stream_group_size']] if not local_complete(s) and not ((out/(s['key']+'.json')).exists() and (out/(s['key']+'.npz')).exists())]\n                if not chunk:continue"),
 ("'saved_conditions':len(list(out.glob('*.npz')))","'saved_conditions':completed_count(out)"),
 ("if stop_after is not None and progress['saved_conditions']>=stop_after:","import_completed()\n                if stop_after is not None and progress['saved_conditions']>=stop_after:"),
 ("assert len(list(out.glob('*.npz')))==1368","assert completed_count(out)==1368\n    import_completed()")]
patched=source
for before,after in changes:
 assert patched.count(before)==1,before
 patched=patched.replace(before,after)
compile(patched,str(original),'exec')
(M/'driver_scheduling.diff').write_text(''.join(difflib.unified_diff(source.splitlines(True),patched.splitlines(True),fromfile='frozen_driver',tofile='migration_driver')))
(M/'execution.json').write_text(json.dumps(dict(pid=os.getpid(),owner='A100 GPU0',local_completed=len(completed),remaining=1368-len(completed),original_driver_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),execution_driver_sha256=hashlib.sha256(patched.encode()).hexdigest(),note='Original code retained unchanged; audited scheduling diff only. Local raw outputs remain on PC; new raw outputs saved here.'),indent=2))
sys.path.insert(0,str(H));sys.argv=[str(original),'gradient_baselines_v2_config.json']
print('MIGRATION_START',len(completed),'reused;',1368-len(completed),'remaining',flush=True)
exec(compile(patched,str(original),'exec'),dict(__name__='__main__',__file__=str(original),local_complete=local_complete,completed_count=completed_count,import_completed=import_completed))
