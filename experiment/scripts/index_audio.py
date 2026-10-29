import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.models import ROOT
from src.data import speech_manifest,urban_manifest
for name,fn in [("speech_commands_v2",speech_manifest),("urbansound8k",urban_manifest)]:
    try:
        rows=fn()
        with (ROOT/"manifests"/(name+"_examples.jsonl")).open("w") as f:
            for row in rows:f.write(json.dumps(row)+"\n")
        print(name,len(rows),"SPLITS_VERIFIED")
    except Exception as e:
        print(name,"NOT_READY",str(e))
