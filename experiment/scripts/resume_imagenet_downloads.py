import concurrent.futures
from prepare_imagenet import ASSETS,fetch
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch,ASSETS))
    print('IMAGENET_ARCHIVE_DOWNLOADS_COMPLETE',flush=True)
