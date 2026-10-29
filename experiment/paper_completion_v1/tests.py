import collections,unittest,tempfile
from pathlib import Path
from unittest.mock import patch as mock_patch
import numpy as np
import torch
from .common import jobs,select_subsets,assignment,CFG
from .components import moments
from .mixed import assemble

class Tests(unittest.TestCase):
 def test_scope(self):
  self.assertEqual(collections.Counter(j['phase'] for j in jobs()),{'decomposition':192,'moment_budget':16,'mixed':120})
  self.assertEqual(len({tuple((j[k]) for k in ['dataset','regime','seed']) for j in jobs() if j['phase']=='mixed'}),12)
 def test_nested_subsets_from_original_pool(self):
  y=np.repeat(np.arange(10),500);ids=np.concatenate([np.arange(i*500,i*500+200) for i in range(10)]);a=select_subsets(ids,y);self.assertEqual(len(a),9)
  for s in CFG['moment_budget']['subset_seeds']:
   small=set()
   for n in CFG['moment_budget']['samples_per_class']:
    ix=a[f'n{n}_s{s}'];self.assertTrue(small.issubset(set(ix)));self.assertTrue(set(ix).issubset(set(ids)));np.testing.assert_array_equal(np.bincount(y[ix]),np.full(10,n));small=set(ix)
 def test_mixed_pixels_preserve_identities_and_balanced_domains(self):
  ids=np.random.default_rng(101).permutation(9000);d=assignment(9000,101);arrays=[np.arange(9000)[:,None]+10000*k for k in range(4)];x=assemble(arrays,ids,d)
  np.testing.assert_array_equal(x[:,0],ids+10000*d);self.assertEqual(len(np.unique(ids)),9000)
  for lo in range(0,len(d),64):np.testing.assert_array_equal(np.bincount(d[lo:lo+64],minlength=4),np.full(4,len(d[lo:lo+64])//4))
  np.testing.assert_array_equal(d,assignment(9000,101));self.assertFalse(np.array_equal(d,assignment(9000,202)))
 def test_affine_components_and_zero_limit(self):
  mp=torch.tensor([[1.,-2.]],dtype=torch.float64);vp=torch.tensor([[2.,4.]],dtype=torch.float64);ms=torch.tensor([[.1,.3]],dtype=torch.float64);vs=torch.tensor([[1.,3.]],dtype=torch.float64);scale=torch.tensor([[2.,.5]]);shift=torch.tensor([[-1.,3.]])
  mt=scale*mp+shift;vt=scale.square()*vp;full=moments(mt,vt,mp,vp,ms,vs,.5,'full');m=moments(mt,vt,mp,vp,ms,vs,.5,'mean_correction_only');v=moments(mt,vt,mp,vp,ms,vs,.5,'variance_correction_only')
  torch.testing.assert_close(full[0],.5*ms+.5*(scale*ms+shift));torch.testing.assert_close(full[1],.5*vs+.5*scale.square()*vs)
  torch.testing.assert_close(m[0],full[0]);torch.testing.assert_close(m[1],vs);torch.testing.assert_close(v[0],ms);torch.testing.assert_close(v[1],full[1])
  for c in ['full','mean_correction_only','variance_correction_only']:
   a,b=moments(mt,vt,mp,vp,ms,vs,0,c);torch.testing.assert_close(a,ms);torch.testing.assert_close(b,vs)
 def test_raw_audit_rejects_metric_drift(self):
  from . import common as cm
  j=dict(phase='decomposition',dataset='cifar10',corruption='gaussian_noise',regime='shuffled',seed=101)
  y=np.arange(9000,dtype=np.int64)%10;ids=np.arange(9000,dtype=np.int64)
  with tempfile.TemporaryDirectory() as tmp,mock_patch.object(cm,'OUT',Path(tmp)):
   folder=cm.directory(j);arrays=dict(indices=ids,labels=y,internal_priors=np.full((141,10),.1,dtype=np.float32),batch_sizes=np.minimum(64,np.arange(9000,0,-64)),mean_correction_only=y.copy())
   cm.save_npz(folder/'predictions.npz',**arrays);row=dict(complete=True,job=j,fingerprint='test',raw_sha256=cm.sha(folder/'predictions.npz'),stream_sha256=cm.ahash(ids),labels_sha256=cm.ahash(y),metrics={'mean_correction_only':cm.metrics(y,y)})
   cm.atomic(folder/'summary.json',row);cm.verify(j,'test')
   arrays['mean_correction_only'][0]=1;cm.save_npz(folder/'predictions.npz',**arrays);row['raw_sha256']=cm.sha(folder/'predictions.npz');cm.atomic(folder/'summary.json',row)
   with self.assertRaises(AssertionError):cm.verify(j,'test')

if __name__=='__main__':unittest.main()
