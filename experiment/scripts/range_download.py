"""Bounded parallel byte ranges for public immutable archives, with resume.
Publisher checksum validation remains mandatory in prepare_assets.py.
"""
import concurrent.futures,json,pathlib,time,urllib.request
def probe(url):
    request=urllib.request.Request(url,headers={"Range":"bytes=0-0","User-Agent":"ccn-research-setup/1.0"})
    with urllib.request.urlopen(request,timeout=40) as response:
        cr=response.headers.get("Content-Range","")
        if response.status!=206 or not cr.startswith("bytes 0-0/"):
            raise ValueError("Server does not support safe byte ranges")
        response.read()
        return int(cr.split("/")[-1])
def download(url,destination,workers=4):
    destination=pathlib.Path(destination)
    size=probe(url)
    folder=destination.with_name(destination.name+".chunks")
    folder.mkdir(exist_ok=True)
    chunk=32*1024*1024
    records=[(i,start,min(size,start+chunk)-1) for i,start in enumerate(range(0,size,chunk))]
    metadata={"url":url,"size":size,"chunk_bytes":chunk}
    marker=folder/"ranges.json"
    if marker.exists() and json.loads(marker.read_text())!=metadata:
        raise ValueError("Range metadata mismatch")
    marker.write_text(json.dumps(metadata))
    # Recover a contiguous prefix from the previous curl download once.
    if destination.exists() and not any(folder.glob("*.bin")):
        remaining=destination.stat().st_size
        if remaining>size:raise ValueError("Oversized partial archive")
        with destination.open("rb") as src:
            for index,start,end in records:
                if remaining<=0:break
                n=min(remaining,end-start+1)
                with (folder/f"{index:05d}.bin").open("wb") as out:
                    while n:
                        b=src.read(min(n,4*1024*1024));out.write(b);n-=len(b);remaining-=len(b)
    def piece(record):
        index,start,end=record
        path=folder/f"{index:05d}.bin"
        length=end-start+1
        for attempt in range(8):
            present=path.stat().st_size if path.exists() else 0
            if present==length:return
            if present>length:raise ValueError("Oversized range")
            try:
                req=urllib.request.Request(url,headers={"Range":f"bytes={start+present}-{end}","User-Agent":"ccn-research-setup/1.0"})
                with urllib.request.urlopen(req,timeout=90) as response:
                    expected=f"bytes {start+present}-{end}/{size}"
                    if response.status!=206 or response.headers.get("Content-Range")!=expected:
                        raise ValueError("Unexpected range response")
                    with path.open("ab") as out:
                        while True:
                            b=response.read1(1024*1024)
                            if not b:break
                            if out.tell()+len(b)>length:raise ValueError("Range overflow")
                            out.write(b)
                if path.stat().st_size!=length:raise IOError("Truncated range")
                return
            except Exception as e:
                print("RANGE_RETRY",destination.name,index,attempt,repr(e),flush=True)
                if attempt==7:raise
                time.sleep(min(60,5*(attempt+1)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(piece,records))
    assembled=destination.with_name(destination.name+".assembling")
    with assembled.open("wb") as out:
        for index,start,end in records:
            with (folder/f"{index:05d}.bin").open("rb") as src:
                while True:
                    b=src.read(4*1024*1024)
                    if not b:break
                    out.write(b)
    if assembled.stat().st_size!=size:raise ValueError("Assembly size mismatch")
    assembled.replace(destination)
    # Keep range pieces until publisher verification succeeds in caller.
