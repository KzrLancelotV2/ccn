"""CPU source-clip checks before scheduling target corruption generation."""
import json
from audio_v1.common import *
from audio_v1.corruptions import CorruptedWaves, author, noise_paths

def run():
    torch.set_num_threads(2);report={'status':'passed','checked':{},'pending':[]}
    for ds,fold in [('speech',0),('urban',1)]:
        row=prepare_splits(ds,fold)['roles']['temperature_check'][:1]
        clean=CorruptedWaves(row,ds,'clean',1)[0][0];source=Waves(row,ds)[0][0];assert torch.equal(clean,source)
        for kind in CFG['corruptions'][ds]:
            if kind=='ENQ':
                try:noise_paths(kind,2)
                except RuntimeError:
                    report['pending'].append('ENQ: QUT downloads must complete before full per-model validation');continue
            for level in (1,2):
                test=CorruptedWaves(row,ds,kind,level);x,_=test[0];y,_=test[0]
                assert torch.equal(x,y) and torch.isfinite(x).all() and len(x)==samples(ds)
                assert not torch.equal(x,clean)
                report['checked'][f'{ds}/{kind}/{level}']={'samples':len(x),'finite':True,'deterministic':True}
                print(ds,kind,level,'passed',flush=True)
    report['status']='passed_available_assets' if report['pending'] else 'passed'
    atomic_json(MAN/'cpu_corruption_tests.json',report)

if __name__=='__main__':run()
