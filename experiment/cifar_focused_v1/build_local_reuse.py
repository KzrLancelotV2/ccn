"""Export only compact audited predictions/priors, never image datasets."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    meta=json.loads(p.with_suffix('.json').read_text());assert digest(p)==meta['raw_sha256']
    with np.load(p) as z:a={k:z[k].copy() for k in z.files}
    for i,n in enumerate(a['method_names']):assert abs(float((a['predictions'][i]==a['labels']).mean())-meta['metrics'][str(n)]['accuracy'])<1e-12
    return meta,a

def main():
    root=Path(sys.argv[1]);dst=Path(__file__).parent/'reuse';dst.mkdir(exist_ok=True)
    records={};base=root/'outputs/research/results'
    for f in sorted((base/'balanced_warmup_v1').glob('*_b64_*seed101.npz')):
        m,a=load(f);ds=m['dataset'];reg='shuffled' if m['regime']=='iid' else m['regime']
        old='__'.join(map(str,[ds,'resnet20',m['corruption'],m['severity'],reg,101]))
        values={k:a[k] for k in ('indices','labels','batch_sizes')};values['internal_priors']=a['priors_new']
        logits=torch.from_numpy(a['warmup_logits']);temperature=float(m['temperature']);pieces=[]
        at=0
        for b in a['batch_sizes']:
            p=(logits[at:at+int(b)]/temperature).softmax(-1)
            pieces.append(((p.sum(0)+1/p.shape[-1])/(int(b)+1)).numpy());at+=int(b)
        values['mean_priors']=np.stack(pieces);values['warmup_native']=logits.argmax(-1).numpy()
        histories=[dict(path=str(f),raw_sha256=digest(f),metadata_sha256=digest(f.with_suffix('.json')))]
        cf=base/'calibrated_em_v1'/f.name;cm,ca=load(cf)
        assert np.array_equal(a['indices'],ca['indices']) and np.array_equal(a['labels'],ca['labels'])
        expected={'cifar10':1.6988685409112365,'cifar100':1.506402400112672}[ds]
        assert abs(cm['temperature']-expected)<1e-10
        values['hybrid_warmup']=ca['predictions'][list(ca['method_names']).index('ccn_native')]
        histories.append(dict(path=str(cf),raw_sha256=digest(cf),metadata_sha256=digest(cf.with_suffix('.json'))))
        if ds=='cifar100':
            lf=base/'learned_layer_alpha_v1'/f.name;lm,la=load(lf)
            selection=base/'learned_layer_alpha_v1/selection_cifar100.json'
            assert digest(selection)==lm['selection_sha256'];assert json.loads(selection.read_text())['global_alpha']==.75
            assert np.array_equal(a['indices'],la['indices']) and np.array_equal(a['labels'],la['labels'])
            np.testing.assert_array_equal(a['priors_new'],la['priors'])
            values['alpha_0.75']=la['predictions'][list(la['method_names']).index('global_native')]
            histories.append(dict(path=str(lf),raw_sha256=digest(lf),metadata_sha256=digest(lf.with_suffix('.json')),selection_sha256=digest(selection)))
        out=dst/(old+'.npz');np.savez_compressed(out,**values)
        records[old]=dict(file=out.name,sha256=digest(out),source_history=histories,source_temperature=temperature,
                          mean_prior_recipe='mean calibrated probabilities, one total uniform pseudo-observation; CPU float32')
    assert len(records)==64,len(records)
    (dst/'manifest.json').write_text(json.dumps(dict(records=records,records_count=len(records),note='Compact derived arrays; original local raw outputs preserved.'),indent=2))
    print(json.dumps(dict(records=len(records),bytes=sum(p.stat().st_size for p in dst.iterdir()))))

if __name__=='__main__':main()
