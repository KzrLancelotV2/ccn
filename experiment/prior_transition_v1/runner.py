"""Same fixed adapters; state crosses class-prior boundaries without notification."""
import argparse, gc, time, random
import torch
from .common import *
install()
from transition_robustness_v1.runner import Pipeline, raw_images, digest_tree

class Adapter:
    def __init__(self,ds,group,s,total):
        self.ds=ds; self.group=group; seed(s)
        if group=='note':
            from note_paper_v1.models import trained,adapter
            name=ds+'_resnet20'; net=trained(name); self.p=adapter(name,net,total); del net
        else: self.p=Pipeline(ds,group,s)
        seed(s)
    def state(self):
        if self.group=='note':
            p=self.p; st=dict(model=p.net.state_dict(),optimizer=p.optimizer.state_dict(),memory=p.mem.__dict__,seen=p.seen,updates=p.updates)
        else: st=self.p.state()
        return digest_tree(dict(adapter=st,python=random.getstate(),numpy=np.random.get_state(),torch=torch.random.get_rng_state(),cuda=torch.cuda.get_rng_state()))
    def __call__(self,x):
        if self.group=='note':
            z=self.p(raw_images(x)); assert torch.isfinite(z).all()
            return {'note':z.argmax(1).cpu().numpy()},None
        values,q=self.p(x)
        if self.group=='ccn_bundle':
            core=install()
            with torch.no_grad():
                self.p.p.configure('source',len(x)); z=self.p.p.model(core.tensor_images(x,self.ds)); assert torch.isfinite(z).all()
                values['source']=z.argmax(1).cpu().numpy()
        return values,q

def release(p):
    del p; gc.collect(); torch.cuda.empty_cache()

def validate(ds,group):
    path=OUT/'validation'/f'{ds}_{group}_gpu{os.environ["CUDA_VISIBLE_DEVICES"]}.json'
    if path.exists():
        m=json.loads(path.read_text()); assert m['passed'] and m['fingerprint']==identity(); return
    if group=='note':
        from note_paper_v1.validation import validate as author_gate
        author_gate(ds+'_resnet20')
    core=install(); x,y=core.clean_data(ds,True)
    # Source-only data: no target selection or adaptation-setting search.
    ix=np.random.default_rng(4001).permutation(len(y))[:256]; parts=[x[ix[i:i+64]] for i in range(0,256,64)]
    p=Adapter(ds,group,101,3*N); before=p.state(); first=[]
    for im in parts:first.append(p(im))
    after=p.state(); assert before!=after; del p; gc.collect(); torch.cuda.empty_cache()
    p=Adapter(ds,group,101,3*N); assert p.state()==before
    # Explicitly traverse two chunks with no reset, as the target runner will.
    at=0
    for chunk in [parts[:2],parts[2:]]:
        for im in chunk:
            values,q=p(im)
            for n,v in values.items(): np.testing.assert_array_equal(v,first[at][0][n])
            if q is not None:np.testing.assert_array_equal(q,first[at][1])
            at+=1
    assert p.state()==after; del p; gc.collect(); torch.cuda.empty_cache()
    atomic(path,dict(passed=True,source_only=True,fingerprint=identity(),fresh_reset_exact=True,chunked_continuation_exact=True,completed_utc=now()))

def run(j):
    fp=identity()
    if (directory(j)/'summary.json').exists(): return verify(j,fp)
    validate(j['dataset'],j['group']); a=stream(j['dataset'],j['seed']); ids=a['indices']; y=a['labels']
    core=install(); pixels,all_y=core.corrupt_data(j['dataset'],j['corruption'],5); assert np.array_equal(all_y[ids],y)
    p=Adapter(j['dataset'],j['group'],j['seed'],3*N); ns=names(j); pred={n:[] for n in ns}; priors=[]; bounds=[]; start=time.perf_counter()
    for phase in range(3):
        before=p.state()
        if bounds: assert before==bounds[-1]['after']
        vals={n:[] for n in ns}; qs=[]
        for lo in range(0,N,B):
            hold(); v,q=p(pixels[ids[phase,lo:lo+B]])
            for n in ns: vals[n].append(v[n])
            if q is not None:qs.append(q)
        for n in ns:pred[n].append(np.concatenate(vals[n]))
        if qs:priors.append(np.stack(qs))
        bounds.append(dict(phase=phase,before=before,after=p.state()))
        if j['group']=='note': assert p.p.seen==(phase+1)*N and p.p.updates==(phase+1)*N//B
        print('CONTINUOUS',key(j),phase,flush=True)
    del p; gc.collect(); torch.cuda.empty_cache()
    for n in ns:a['continuous_'+n]=np.stack(pred[n]);a['reset_'+n]=a['continuous_'+n].copy()
    if priors:a['continuous_priors']=np.stack(priors);a['reset_priors']=a['continuous_priors'].copy()
    for phase in [1,2]:
        p=Adapter(j['dataset'],j['group'],j['seed'],N); vals={n:[] for n in ns}; qs=[]
        for lo in range(0,N,B):
            hold(); v,q=p(pixels[ids[phase,lo:lo+B]])
            for n in ns:vals[n].append(v[n])
            if q is not None:qs.append(q)
        for n in ns:a['reset_'+n][phase]=np.concatenate(vals[n])
        if qs:a['reset_priors'][phase]=np.stack(qs)
        del p; gc.collect(); torch.cuda.empty_cache()
    dest=directory(j); save_npz(dest/'predictions.npz',**a)
    atomic(dest/'summary.json',dict(complete=True,job=j,fingerprint=fp,raw_sha256=sha(dest/'predictions.npz'),metrics=measurements(a,ns),boundaries=bounds,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],seconds=time.perf_counter()-start,completed_utc=now()))
    result=verify(j,fp); print('COMPLETE',key(j),flush=True); return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--jobs',required=True); args=ap.parse_args(); setup(); identity()
    for j in json.loads(Path(args.jobs).read_text()):run(j)
