"""Resume only the five incomplete QUT audio archives, retaining valid bytes."""
import sys, json, fcntl, concurrent.futures, subprocess, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import prepare_assets as assets
from range_download import download

def run():
    lock=(ROOT/'manifests/audio_v1/qut.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    names={'qutnoisecafe','qutnoisecar','qutnoisehome','qutnoisereverb','qutnoisestreet'}
    def one(a):
        marker=ROOT/'manifests'/('asset_'+a['name']+'.json')
        if marker.exists() and json.loads(marker.read_text()).get('status')=='ready':return
        dest=ROOT/'downloads'/a['filename'];partial=dest.with_name(dest.name+'.part')
        assets.save(a,'resuming_audio_v1',partial=str(partial))
        try:
            download(a['url'],partial,workers=2)
            with zipfile.ZipFile(partial) as z:
                bad=z.testzip()
                if bad:raise ValueError('CRC failure: '+bad)
            partial.replace(dest);assets.fetch(a)
        except Exception as e:
            assets.save(a,'failed',error=repr(e));raise
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one,[a for a in assets.A if a['name'] in names]))
    print('QUT_AUDIO_READY',flush=True)

if __name__=='__main__':run()
