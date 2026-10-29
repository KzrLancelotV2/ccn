"""Setup status from manifests and resumable download pieces."""
from pathlib import Path
import json,collections
root=Path(__file__).resolve().parents[1]
requested=json.loads((root/"manifests/assets_requested.json").read_text())
counts=collections.Counter()
for asset in requested:
    path=root/"manifests"/("asset_"+asset["name"]+".json")
    state=json.loads(path.read_text()) if path.exists() else {"status":"queued"}
    status=state["status"]
    counts[status]+=1
    part=root/"downloads"/(asset["filename"]+".part")
    chunks=part.with_name(part.name+".chunks")
    size=sum(p.stat().st_size for p in chunks.glob("*.bin")) if chunks.exists() else part.stat().st_size if part.exists() else 0
    extra=f" {size/1e6:.1f} MB received" if size else ""
    print(f"{asset['name']:25} {status:12}{extra}",state.get("error",""))
print("SUMMARY",dict(counts))
for name in ["environment.lock.txt","smoke.json","local_code_parity.json","audio_smoke.json"]:
    path=root/"manifests"/name
    if not path.exists():print(name,"pending")
    elif name.endswith(".json"):
        value=json.loads(path.read_text())
        print(name,"present",value.get("all_passed",value.get("passed","see details")))
    else:print(name,"present")
