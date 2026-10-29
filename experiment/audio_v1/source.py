"""Resumable source-only fine-tuning. Never reads test labels for selection."""
import argparse, time, json, math, os
import numpy as np
import torch
from torch.nn import functional as F
from audio_v1.common import *

def train(dataset,fold):
    seed_all(CFG['source_seed']);torch.set_num_threads(8)
    name=job_name(dataset,fold);dest=CKPT/name;dest.mkdir(parents=True,exist_ok=True)
    done=dest/'COMPLETE.json'
    if done.exists():
        info=json.loads(done.read_text());assert digest(dest/'best.pt')==info['checkpoint_sha256'];return info
    split=prepare_splits(dataset,fold);roles=split['roles'];cfg=CFG['source']
    dl=loader(roles['train'],dataset,cfg['batch_size'],True,cfg['workers'])
    vl=loader(roles['validation'],dataset,cfg['batch_size'],False,cfg['workers'])
    model=new_model(dataset);model.source_training=True
    for p in model.parameters():p.requires_grad_(True)
    for mod in [model.backbone.spectrogram_extractor,model.backbone.logmel_extractor,model.backbone.fc_audioset]:mod.requires_grad_(False)
    opt=torch.optim.AdamW([{'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':cfg['backbone_lr']},{'params':model.head.parameters(),'lr':cfg['head_lr']}],weight_decay=cfg['weight_decay'])
    epochs=cfg['speech_epochs'] if dataset=='speech' else cfg['urban_epochs']
    best=float('inf');stale=0;start=0;history=[]
    last=dest/'last.pt'
    if last.exists():
        s=torch.load(last,map_location='cpu',weights_only=False);assert s['protocol_sha256']==digest(HERE/'protocol.json')
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);start=s['epoch']+1;best=s['best'];stale=s['stale'];history=s['history']
        torch.set_rng_state(s['rng']);torch.cuda.set_rng_state_all(s['cuda_rng']);np.random.set_state(s['np_rng']);random.setstate(s['py_rng'])
    else:
        initial=evaluate(model,vl);atomic_json(dest/'initial_validation.json',initial)
    for epoch in range(start,epochs):
        tic=time.time();model.train();total=correct=n=0
        scale=.5*(1+math.cos(math.pi*epoch/epochs))
        for pg,base in zip(opt.param_groups,[cfg['backbone_lr'],cfg['head_lr']]):pg['lr']=base*max(.05,scale)
        for step,(x,y) in enumerate(dl):
            x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x);loss=F.cross_entropy(z,y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite source loss')
            loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True);opt.step()
            total+=loss.item()*len(y);correct+=(z.argmax(1)==y).sum().item();n+=len(y)
            if step%50==0:
                atomic_json(MAN/(name+'_training.json'),{'status':'training','pid':os.getpid(),'epoch':epoch+1,'step':step,'steps':len(dl),'train_loss':total/n,'train_accuracy':correct/n,'elapsed_epoch_seconds':time.time()-tic})
                print(json.dumps({'job':name,'epoch':epoch+1,'step':step,'loss':total/n,'accuracy':correct/n}),flush=True)
        val=evaluate(model,vl);row={'epoch':epoch+1,'train_loss':total/n,'train_accuracy':correct/n,'validation':val,'seconds':time.time()-tic};history.append(row)
        if val['loss']<best:
            best=val['loss'];stale=0;atomic_torch(dest/'best.pt',{'model':model.state_dict(),'epoch':epoch,'validation':val,'protocol_sha256':digest(HERE/'protocol.json'),'split_sha256':digest(MAN/(name+'_split.json'))})
        else:stale+=1
        atomic_torch(last,{'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'best':best,'stale':stale,'history':history,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'np_rng':np.random.get_state(),'py_rng':random.getstate(),'protocol_sha256':digest(HERE/'protocol.json')})
        atomic_json(dest/'history.json',history);print(json.dumps(row),flush=True)
        if epoch+1>=cfg['minimum_epochs'] and stale>=cfg['patience']:break
    state=torch.load(dest/'best.pt',map_location='cpu',weights_only=False)
    majority=max(split['audit']['validation']['class_counts'])/len(roles['validation'])
    passed=state['validation']['accuracy']>majority+.10
    result={'status':'complete' if passed else 'quality_gate_failed','job':name,'validation':state['validation'],'majority_accuracy':majority,'epochs':len(history),'checkpoint_sha256':digest(dest/'best.pt'),'protocol_sha256':digest(HERE/'protocol.json'),'split_sha256':digest(MAN/(name+'_split.json')),'test_evaluated':False}
    atomic_json(dest/('COMPLETE.json' if passed else 'QUALITY_GATE_FAILED.json'),result)
    if not passed:raise RuntimeError(f'{name}: source quality gate failed')
    atomic_json(MAN/(name+'_training.json'),result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['speech','urban']);ap.add_argument('--fold',type=int,default=0);a=ap.parse_args();train(a.dataset,a.fold)
