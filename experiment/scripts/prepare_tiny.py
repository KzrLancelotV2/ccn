"""Download only the user-selected small vision replacement; no GPU work."""
import concurrent.futures
import datetime
import json
import time
from prepare_assets import R, fetch

ASSETS = [
    dict(name='tiny_imagenet', url='https://scidata.sjtu.edu.cn/records/swpcp-01e87/files/tiny-imagenet-200.zip?download=1',
         filename='tiny-imagenet-200.zip', checksum='md5:90528d7ca1a48142e341f4ef8d21d0de',
         extract='tiny_imagenet', reuse=None),
    dict(name='tiny_imagenetc', url='https://zenodo.org/records/8206060/files/Tiny-ImageNet-C.tar?download=1',
         filename='Tiny-ImageNet-C.tar', checksum='md5:f9c9a9dbdc11469f0b850190f7ad8be1',
         extract='tiny_imagenetc', reuse=None),
]


if __name__ == '__main__':
    for attempt in range(3):
        pending = [a for a in ASSETS if not (R/'manifests'/('asset_'+a['name']+'.json')).exists()
                   or json.loads((R/'manifests'/('asset_'+a['name']+'.json')).read_text()).get('status') != 'ready']
        if not pending:
            break
        if attempt:
            time.sleep(30)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(fetch, pending))
    records = [json.loads((R/'manifests'/('asset_'+a['name']+'.json')).read_text()) for a in ASSETS]
    complete = all(a.get('status') == 'ready' for a in records)
    (R/'manifests/tiny_downloads_complete.json').write_text(json.dumps(dict(
        complete=complete, updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        assets=records, gpu_experiments_started=False, optional_extra_corruptions_downloaded=False), indent=2))
    if not complete:
        raise RuntimeError('Tiny dataset download incomplete; inspect individual asset manifests')
    print('TINY_DATASETS_VERIFIED_AND_EXTRACTED', flush=True)
