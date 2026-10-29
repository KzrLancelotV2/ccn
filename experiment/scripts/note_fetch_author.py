"""Download the exact public author checkpoint archive via Drive connector relay."""
import sys,os,hashlib,json,zipfile
from pathlib import Path
import requests
root=Path(__file__).resolve().parents[1];out=root/'checkpoints/note_author_cifar10';out.mkdir(parents=True,exist_ok=True)
p=out/'cifar10.zip';expected=249904870
if not p.exists():
 with requests.get(os.environ['NOTE_ARCHIVE_URL'],stream=True,timeout=(20,60)) as r:
  r.raise_for_status()
  with p.with_suffix('.partial').open('wb') as f:
   for b in r.iter_content(1024*1024):f.write(b)
 assert p.with_suffix('.partial').stat().st_size==expected
 p.with_suffix('.partial').replace(p)
assert p.stat().st_size==expected
with zipfile.ZipFile(p) as z:
 assert z.testzip() is None
 members=[]
 for info in z.infolist():
  target=(out/info.filename).resolve();assert target.is_relative_to(out.resolve())
  members.append(dict(name=info.filename,bytes=info.file_size))
  if not info.is_dir():z.extract(info,out)
r=dict(source='https://drive.google.com/file/d/1YsyHY3rFCaWWDTOVh-RuI1I2bJ5i9Yey/view',author_repository='https://github.com/TaesikGong/NOTE',bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),zip_crc_passed=True,members=members,selection_rule='Use published source seed0 with IABN k4, chosen before measuring its accuracy.')
(out/'DOWNLOAD.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
