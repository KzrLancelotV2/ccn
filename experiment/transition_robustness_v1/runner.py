"""Native frozen adapters in continuous six-segment streams; labels score only."""
import argparse,gc,random,sys,time
import torch
from .common import *
sys.path.insert(0,str(ARCHIVE/'outputs/research'))
from core import setup,obtain_predictor,estimate_prior,tensor_images,corrupt_data
from balanced_warmup import BalancedWarmup
from src.vision_study import make_predictor
OLD=json.loads((ARCHIVE/'config.json').read_text())

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def raw_images(x):return torch.as_tensor(np.ascontiguousarray(x.transpose(0,3,1,2)),device='cuda').float().div_(255)
def digest_tree(value):
    h=hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            t=x.detach().cpu().contiguous();h.update(str((t.dtype,t.shape)).encode());h.update(t.numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):h.update(str(k).encode());visit(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x:visit(v)
        else:h.update(repr(x).encode())
    visit(value);return h.hexdigest()

class Pipeline:
    def __init__(self,ds,group,seed):
        self.ds=ds;self.group=group;self.seed=seed;seed_all(seed)
        if group=='ccn_bundle':
            self.p=obtain_predictor(ds,'resnet20');self.p.model.requires_grad_(False)
            self.w=BalancedWarmup(ds,'resnet20');self.w.reset()
            self.tw=OLD['warmup_temperatures'][ds+'_resnet20']
        else:self.model=make_predictor(dict(dataset=ds,architecture='resnet20',method=group,seed=seed),'cuda')
        seed_all(seed)
    def state(self):
        if self.group=='ccn_bundle':d={'warmup':self.w.model.state_dict(),'corrector':self.p.model.state_dict()}
        else:
            d={'model':self.model.state_dict()}
            if hasattr(self.model,'optimizer'):d['optimizer']=self.model.optimizer.state_dict()
            for n in ['current_model_probs','num_samples_update_1','num_samples_update_2']:
                if hasattr(self.model,n):d[n]=getattr(self.model,n)
        d['cpu_rng']=torch.random.get_rng_state();return digest_tree(d)
    def __call__(self,pixels):
        with torch.no_grad():
            if self.group=='ccn_bundle':
                images=tensor_images(pixels,self.ds);warm=self.w.predict(images);q=estimate_prior(warm/self.tw,len(images),'em')
                result={'balanced_bn':warm.detach()}
                for name,mode in [('ccn','ccn'),('matched_hybrid','hybrid')]:
                    self.p.configure(mode,len(images),q,alpha=.5);result[name]=self.p.model(images).detach()
                self.w.update(images,warm)
            else:result={self.group:self.model(raw_images(pixels)).detach()};q=None
        assert all(torch.isfinite(z).all() for z in result.values()),'Nonfinite logits'
        return {n:z.argmax(-1).cpu().numpy().astype(np.int16) for n,z in result.items()},None if q is None else q.cpu().numpy()[0]

def preflight():
    """Small numerical/reset/transition replay tests before benchmark dispatch."""
    setup();torch.use_deterministic_algorithms(True);rows=[]
    for ds in CFG['datasets']:
      for group in CFG['groups']:
        # Three clean and three corrupted batches test saved port parity and continuation.
        ca,_=control(ds,'clean','shuffled',101);ga,_=control(ds,'gaussian_noise','shuffled',101)
        xc,y=corrupt_data(ds,'clean',0);xg,yg=corrupt_data(ds,'gaussian_noise',5)
        assert np.array_equal(y,yg)
        parts=[xc[ca['indices'][i*64:(i+1)*64]] for i in range(3)]+[xg[ga['indices'][i*64:(i+1)*64]] for i in range(3)]
        p=Pipeline(ds,group,101);start=p.state();outputs=[]
        for i,x in enumerate(parts):
            a,q=p(x);outputs.append(a)
            if i<3:
                for n,v in a.items():np.testing.assert_array_equal(v,ca[n][i*64:(i+1)*64],err_msg=f'{ds}/{group}/clean parity')
            if i==2:boundary=p.state()
        assert p.state()!=start,'Stateful adapter did not change state'
        final=p.state();del p;gc.collect();torch.cuda.empty_cache()
        p=Pipeline(ds,group,101);assert p.state()==start,'Fresh construction failed to restore complete state'
        # Run again with an explicit boundary, preserving object and all adapter state.
        i=0
        for part in [parts[:3],parts[3:]]:
            if i==3:assert p.state()==boundary,'Boundary changed persistent state'
            for x in part:
                a,q=p(x)
                for n,v in a.items():np.testing.assert_array_equal(v,outputs[i][n])
                i+=1
        assert p.state()==final,'Splitting stream changed final adapter state'
        del p;gc.collect();torch.cuda.empty_cache()
        # Fresh corrupted prefix matches saved reset control independently of clean history.
        p=Pipeline(ds,group,101)
        for i,x in enumerate(parts[3:]):
            a,q=p(x)
            for n,v in a.items():np.testing.assert_array_equal(v,ga[n][i*64:(i+1)*64],err_msg=f'{ds}/{group}/corrupt parity')
        del p;gc.collect();torch.cuda.empty_cache()
        rows.append(dict(dataset=ds,group=group,passed=True,reset_replay=True,split_stream_equivalence=True,saved_prefix_images=384))
        print('PREFLIGHT',ds,group,'passed',flush=True)
    atomic(OUT/f'preflight_gpu_{os.environ["CUDA_VISIBLE_DEVICES"]}.json',dict(passed=True,rows=rows,completed_utc=now()))

def run(j,identity):
    dest=OUT/'conditions'/key(j)
    if (dest/'summary.json').exists():return verify(j,identity)
    p=Pipeline(j['dataset'],j['group'],j['seed']);names=BUNDLE if j['group']=='ccn_bundle' else [j['group']]
    outputs={n:[] for n in names};indices=[];labels=[];qs=[];meta=[];bounds=[];start=time.monotonic()
    for si,c in enumerate(segments(j['direction'])):
        hold();a,reference=control(j['dataset'],c,j['regime'],j['seed']);ids=a['indices'];before=p.state()
        if bounds:assert before==bounds[-1]['after'],'State changed across segment boundary'
        x,y=corrupt_data(j['dataset'],c,0 if c=='clean' else 5);np.testing.assert_array_equal(y[ids],a['labels'])
        predictions={n:[] for n in names};priors=[]
        for at in range(0,len(ids),64):
            v,q=p(x[ids[at:at+64]])
            for n in names:predictions[n].append(v[n])
            if q is not None:priors.append(q)
        for n in names:
            predictions[n]=np.concatenate(predictions[n]);outputs[n].append(predictions[n])
            if si==0:np.testing.assert_array_equal(predictions[n],a[n],err_msg=f'Full clean replay mismatch: {key(j)}/{n}')
        if priors:qs.append(np.stack(priors))
        after=p.state();bounds.append(dict(segment=si,before=before,after=after))
        labels.append(a['labels']);indices.append(ids)
        meta.append(dict(segment=si,corruption=c,accuracy={n:float(np.mean(predictions[n]==a['labels'])) for n in names},reset_accuracy={n:reference['accuracy'][n] for n in names}))
        atomic(OUT/f'worker_status_{os.environ["CUDA_VISIBLE_DEVICES"]}.json',dict(job=j,segment_complete=si+1,segments=6,updated_utc=now()))
        print('SEGMENT',key(j),si,c,flush=True)
    arrays={n:np.stack(v) for n,v in outputs.items()}
    if qs:arrays['internal_priors']=np.stack(qs)
    save(dest/'predictions.npz',indices=np.stack(indices),labels=np.stack(labels),**arrays)
    atomic(dest/'summary.json',dict(complete=True,job=j,fingerprint=identity,raw_sha256=sha(dest/'predictions.npz'),segments=meta,boundaries=bounds,first_clean_exact_replay=True,wall_seconds=time.monotonic()-start,completed_utc=now()))
    del p;gc.collect();torch.cuda.empty_cache();return verify(j,identity)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--jobs');a=ap.parse_args()
    if a.preflight:return preflight()
    setup();torch.use_deterministic_algorithms(True);identity=fingerprint()
    for j in json.loads(Path(a.jobs).read_text()):hold();run(j,identity)
if __name__=='__main__':main()
