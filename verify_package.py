"""Verify the archive without downloading data or running inference."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
def verify():
    manifest=json.loads((ROOT/'SHA256.json').read_text())
    for name,expected in manifest.items():
        p=ROOT/name
        assert p.is_file(),f'Missing: {name}'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==expected,f'Changed: {name}'
    print(f'Verified {len(manifest)} packaged files')
if __name__=='__main__':verify()
