"""Finite native evaluation, retaining logits and state diagnostics per stream."""
import argparse
import gc
import os
import time
import traceback
import torch
from .common import *
from .adapters import source_model,build,forward,artifact


def predict(a,method,images,y,ids):
    x=rgb(images,ids);parts=[];traces=[];losses=[]
    for at in range(0,len(ids),64):
        hold();z,t,ls=forward(a,method,x[at:at+64])
        parts.append(z.cpu());traces.append(t);losses.append(ls)
    logits=torch.cat(parts).numpy();pred=logits.argmax(1);labels=y[ids]
    arrays=dict(logits=logits,predictions=pred,indices=ids,labels=labels,
                trace=np.asarray(traces),losses=np.asarray(losses))
    summary=dict(samples=len(ids),metrics=metrics(pred,labels),stream_sha256=ahash(ids),labels_sha256=ahash(labels))
    del x;return arrays,summary


def reset_job(j,c):
    return dict(phase='main',profile=j['profile'],corruption=c,severity=0 if c=='clean' else 5,
                regime=j['regime'],seed=j['seed'],method=j['method'])


def run(j,fp,net):
    hold()
    if (directory(j)/'summary.json').exists():return verify(j,fp)
    seed(j['seed']);a=build(j['method'],j['profile'],net)
    start=time.perf_counter();arrays={};segments=[]
    for i,c in enumerate(segment_names(j)):
        images,y,ids=get_stream(j,c)
        if j['phase']=='prior_transition':
            for phase,phase_ids in enumerate(ids):
                part,s=predict(a,j['method'],images,y,phase_ids);s.update(corruption=c,prior_phase=phase)
                if phase==0:reset=part['predictions'].copy()
                else:
                    # Source reconstruction; no RNG perturbation to the continuous adapter.
                    cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
                    fresh=build(j['method'],j['profile'],net)
                    reset_part,_=predict(fresh,j['method'],images,y,phase_ids);reset=reset_part['predictions'];del fresh,reset_part
                    torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng)
                part['reset_predictions']=reset;s['reset_metrics']=metrics(reset,part['labels'])
                s['first5_accuracy']=float(np.mean(part['predictions'][:320]==part['labels'][:320]))
                s['last5_accuracy']=float(np.mean(part['predictions'][-320:]==part['labels'][-320:]))
                arrays.update({f'{phase}_{k}':v for k,v in part.items()});segments.append(s)
            break
        part,s=predict(a,j['method'],images,y,ids);s['corruption']=c
        if j['phase']=='transition':
            rj=reset_job(j,c);rm=verify(rj,fp)
            with np.load(rm['raw_path'],allow_pickle=False) as z:
                prefix='' if rm.get('reused_pilot') else '0_'
                assert np.array_equal(ids,z[prefix+'indices']) and np.array_equal(part['labels'],z[prefix+'labels'])
                reset=z[prefix+'predictions'].copy()
            if i==0:assert np.array_equal(part['predictions'],reset),'Initial segment replay mismatch'
            part['reset_predictions']=reset;s['reset_metrics']=metrics(reset,part['labels']);s['reset_raw_sha256']=rm['raw_sha256']
            s['first10_accuracy']=float(np.mean(part['predictions'][:640]==part['labels'][:640]))
            s['last10_accuracy']=float(np.mean(part['predictions'][-640:]==part['labels'][-640:]))
        arrays.update({f'{i}_{k}':v for k,v in part.items()});segments.append(s)
    torch.cuda.synchronize()
    p=directory(j)/'predictions.npz';save_npz(p,**arrays)
    result=dict(complete=True,job=j,fingerprint=fp,raw_path=str(p),raw_sha256=sha(p),segments=segments,
                source_refiner_manifest_sha256=sha(artifact(j['profile'])/'COMPLETE.json'),
                samples=sum(s['samples'] for s in segments),seconds=time.perf_counter()-start,
                physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],device=torch.cuda.get_device_name(),
                timing_qualification='Pipeline wall time, not isolated latency.',completed_utc=now())
    atomic(directory(j)/'summary.json',result);verify(j,fp)
    print(json.dumps(dict(job=j,complete=True,seconds=result['seconds'])),flush=True)
    del a,arrays;gc.collect();torch.cuda.empty_cache();return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);args=p.parse_args()
    setup();fp=identity();js=json.loads(Path(args.jobs).read_text());name=js[0]['profile'];method=js[0]['method']
    assert all(j['profile']==name and j['method']==method for j in js)
    gate=json.loads((OUT/'validation'/f'{method}__{name}.json').read_text());assert gate['passed'] and gate['fingerprint']==fp
    net=source_model(name)
    for j in js:
        atomic(OUT/f'worker_{os.environ["CUDA_VISIBLE_DEVICES"]}.json',dict(stage='running',job=j,pid=os.getpid(),updated_utc=now()))
        try:run(j,fp,net)
        except Exception as e:
            atomic(directory(j)/'FAILURE.json',dict(job=j,error=repr(e),traceback=traceback.format_exc(),fingerprint=fp,failed_utc=now()));raise


if __name__=='__main__':main()
