"""Assemble exact saved reset controls without new GPU evaluation."""
import gzip
from .common import *

def read_raw(p):
    with np.load(p,allow_pickle=False) as z:return {n:z[n].copy() for n in z.files}
def main():
    export=json.loads((PKG/'reuse/manifest.json').read_text());legacy=json.load(gzip.open(ROOT/'manifests/legacy_results.json.gz','rt'))
    imported={}
    for ds in CFG['datasets']:
      for c in ['clean']+CFG['corruptions']:
       for r in CFG['regimes']:
        for seed in CFG['seeds']:
          k=control_key(ds,c,r,seed);arrays={};provenance=[]
          def merge(a,names,proof):
            nonlocal arrays
            if not arrays:arrays={n:a[n] for n in ['indices','labels']}
            else:
                for n in ['indices','labels']:np.testing.assert_array_equal(arrays[n],a[n])
            for dest,src in names.items():
                v=a[src] if 'method_names' not in a else a['predictions'][a['method_names'].tolist().index(src)]
                if dest in arrays:np.testing.assert_array_equal(v,arrays[dest])
                arrays[dest]=v.astype(np.int16)
            provenance.append(proof)
          for entry in export['records'].get(k,[]):
            p=PKG/'reuse'/entry['file'];assert sha(p)==entry['compact_sha256'];a=read_raw(p)
            merge(a,{n:n for n in entry['methods']},entry)
          for method,old in [('tent','tent_adam'),('eata','eata'),('tribe','tribe')]:
            if method in arrays:continue
            matches=[v for v in legacy['rows'] if v['job']==dict(dataset=ds,architecture='resnet20',method=method,corruption=c,severity=1 if c=='clean' else 5,regime=r,seed=seed)]
            assert len(matches)==1,(k,method)
            meta=matches[0];p=Path(meta['provenance']['raw']);assert p.is_file(),p;assert sha(p)==meta['provenance']['raw_sha256']
            merge(read_raw(p),{method:old},meta['provenance'])
          stem=f'{ds}__resnet20__{c}__{1 if c=="clean" else 5}__{r}__{seed}'
          p=ROOT/'results/ccn_final_output_v1/ablations'/stem/'summary.json';m=json.loads(p.read_text());raw=Path(m['raw_path']);assert sha(raw)==m['raw_sha256']
          a=read_raw(raw);merge(a,{'ccn':'no_output_em','matched_hybrid':'hybrid_normalization_native'},dict(path=str(p),sha256=sha(raw)))
          for method in ['batch_bn','ttn']:
            p=ROOT/'results/vision_v1'/f'{ds}__resnet20__{method}__{c}__{1 if c=="clean" else 5}__{r}__{seed}'/'summary.json'
            m=json.loads(p.read_text());raw=p.parent/'predictions.npz';assert sha(raw)==m['predictions_sha256']
            a=read_raw(raw);merge(a,{method:'native'},dict(path=str(p),sha256=sha(raw)))
          assert set(CFG['methods']).issubset(arrays),(k,arrays.keys())
          assert len(arrays['labels'])==9000 and len(np.unique(arrays['indices']))==9000
          dest=OUT/'controls'/k;save(dest/'predictions.npz',**arrays)
          atomic(dest/'summary.json',dict(complete=True,raw_sha256=sha(dest/'predictions.npz'),indices_sha256=ahash(arrays['indices']),labels_sha256=ahash(arrays['labels']),accuracy={n:float(np.mean(arrays[n]==arrays['labels'])) for n in CFG['methods']},provenance=provenance))
          imported[k]=sha(dest/'summary.json')
    atomic(OUT/'REUSE_COMPLETE.json',dict(complete=True,controls=len(imported),native_method_streams=len(imported)*len(CFG['methods']),files=imported,created_utc=now()))
    print('REUSE_COMPLETE',len(imported),flush=True)
if __name__=='__main__':main()
