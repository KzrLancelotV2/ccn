"""Pinned DHAuDS transforms, per-clip deterministic realizations, fold-safe cache.

Only transform classes are compiled from the pinned author's AST; their bodies
are unchanged. This avoids dataset constructors that would download duplicates.
Our generated streams are a documented protocol variant, not published scores.
"""
import ast, functools, sys
from audio_v1.common import *

@functools.lru_cache(None)
def author():
    import torchaudio
    path=ROOT/'third_party/DHAuDS/lib/corruption.py';tree=ast.parse(path.read_text())
    wanted={'WHN','DynEN','DynPSH','DynTST'}
    body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in wanted]
    assert {n.name for n in body}==wanted
    env={'torch':torch,'nn':nn,'random':random,'add_noise':torchaudio.functional.add_noise,'pitch_shift':torchaudio.functional.pitch_shift}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),env)
    const={};cp=ROOT/'third_party/DHAuDS/lib/constants.py';exec(compile(cp.read_text(),str(cp),'exec'),const)
    return env,const

def read_at(path,sr):
    import soundfile as sf
    import torchaudio
    x,rate=sf.read(path,dtype='float32',always_2d=True);x=torch.from_numpy(x.mean(1))[None]
    if rate!=sr:x=torchaudio.functional.resample(x,rate,sr)
    return x

def noise_paths(kind,level):
    _,const=author();names=const[f'{kind}_NOISE_L{level}_LIST']
    if kind=='ENSC':
        paths=[ROOT/'data/speech_commands_v2/_background_noise_'/f'{name}.wav' for name in names]
    elif kind.startswith('END'):
        allpaths=sorted((ROOT/'data/demand').rglob('*.wav'));paths=[p for p in allpaths if any(name in p.parts for name in names)]
    elif kind=='ENQ':
        for asset in ['qutnoisecafe','qutnoisecar','qutnoisehome','qutnoisereverb','qutnoisestreet']:
            state=json.loads((ROOT/'manifests'/f'asset_{asset}.json').read_text())
            if state['status']!='ready':raise RuntimeError(f'QUT audio not ready: {asset}')
        allpaths=sorted(p for p in (ROOT/'data/qut_noise').rglob('*') if p.suffix.lower()=='.wav')
        paths=[p for p in allpaths if any(name in str(p).upper() for name in names)]
    else:raise ValueError(kind)
    if not paths or any(not p.is_file() for p in paths):raise RuntimeError(f'Missing {kind} noise files')
    for name in names:
        if not any(name.lower() in str(p).lower() for p in paths):raise RuntimeError(f'Missing noise category {name}')
    return paths

class NoiseList:
    def __init__(self,paths,sr):self.paths=paths;self.sr=sr;self.last=None;self.value=None
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        if i!=self.last:self.value=read_at(self.paths[i],self.sr);self.last=i
        return self.value

def transform(kind,level,sr,ds):
    a,c=author()
    if kind=='clean':return lambda x:x
    if kind=='WHN':
        lo,step,hi=c[f'DYN_WHN_L{level}'];return a['WHN'](lo,hi,step)
    if kind in ('ENQ','END1','END2','ENSC'):
        lo,step,hi=c[f'DYN_SNR_L{level}'];return a['DynEN'](NoiseList(noise_paths(kind,level),sr),lo,hi,step)
    if kind=='PSH':
        lo,hi=c[f'DYN_PSH_L{level}'];return a['DynPSH'](sr,lo,hi,True)
    if kind=='TST':
        lo,step,hi=c[f'DYN_TST_L{level}'];return a['DynTST'](lo,hi,step,is_bidirection=ds!='speech')
    raise ValueError(kind)

class CorruptedWaves(Dataset):
    def __init__(self,rows,ds,kind,level):
        self.rows=rows;self.ds=ds;self.kind=kind;self.level=level;self.sr=16000 if ds=='speech' else 44100;self.tf=None
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        import torchaudio
        r=self.rows[i]
        # Stable identity seed does not depend on method, stream order or worker.
        sid=int(hashlib.sha256(f'2025/{self.ds}/{r["path"]}/{self.kind}/{self.level}'.encode()).hexdigest()[:8],16)
        random.seed(sid);torch.manual_seed(sid);np.random.seed(sid)
        x=read_at(r['path'],self.sr)
        n=self.sr*(1 if self.ds=='speech' else 4)
        if self.kind!='TST':x=torch.from_numpy(pad_wave(x[0].numpy(),n))[None]
        if self.tf is None:self.tf=transform(self.kind,self.level,self.sr,self.ds)
        x=self.tf(x)
        # Unified fixed-duration frontend; Urban stretched clips are centered and
        # cropped back to four seconds. This differs from DHAuDS variable padding.
        x=torch.from_numpy(pad_wave(x[0].numpy(),n))[None]
        x=torchaudio.functional.resample(x,self.sr,32000)[0]
        assert len(x)==samples(self.ds) and torch.isfinite(x).all()
        return x,r['label']

def cache_features(ds,fold,kind,level):
    name=job_name(ds,fold);base=ROOT/'data/audio_v1_features'/name;base.mkdir(parents=True,exist_ok=True)
    path=base/f'{kind}_L{level}.npy';marker=path.with_suffix('.json')
    rows=prepare_splits(ds,fold)['roles']['test'];labels=np.asarray([r['label'] for r in rows])
    if marker.exists():
        info=json.loads(marker.read_text());assert info['n']==len(rows) and info['complete'];assert digest(path)==info['sha256'];return path,labels,info
    # Four CPU workers only. Large pitch-resampling kernels otherwise multiply
    # host memory substantially. The only GPU operation here is fixed frontend.
    dsobj=CorruptedWaves(rows,ds,kind,level)
    dl=DataLoader(dsobj,batch_size=32,num_workers=2,pin_memory=True,persistent_workers=True)
    model=new_model(ds).eval();tmp=path.with_suffix('.partial.npy');arr=None;pos=0
    with torch.no_grad():
        for x,y in dl:
            mel=model.frontend(x.cuda()).cpu().numpy()
            if arr is None:arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(rows),*mel.shape[1:]))
            assert np.array_equal(y.numpy(),labels[pos:pos+len(y)])
            arr[pos:pos+len(y)]=mel;pos+=len(y)
    assert pos==len(rows);arr.flush();del arr,model;tmp.replace(path);torch.cuda.empty_cache()
    info={'complete':True,'n':len(rows),'sha256':digest(path),'dataset':ds,'fold':fold,'corruption':kind,'level':level,'transform_sha256':digest(ROOT/'third_party/DHAuDS/lib/corruption.py'),'constants_sha256':digest(ROOT/'third_party/DHAuDS/lib/constants.py'),'preprocessing':'native corruption at 16k/44.1k; mono, centered fixed duration, resample32k, exact float32 CNN14 logmel; no PCM16 quantization','split_sha256':digest(MAN/(name+'_split.json'))}
    atomic_json(marker,info);return path,labels,info
