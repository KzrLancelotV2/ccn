"""CPU-only checks of dependency gating and the new family integration mechanics."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from .common import *

class Checks(unittest.TestCase):
    def test_finite_unique_scope(self):
        for fn,n in [(clean_jobs,90),(backbone_jobs,360),(feature_jobs,16)]:
            jobs=fn();self.assertEqual(len(jobs),n);self.assertEqual(len({key(j) for j in jobs}),n)
        self.assertEqual(CFG['backbone']['architecture'],'mobilenetv2_x1_0')
        self.assertEqual(CFG['backbone']['saved_baselines'],[])
        self.assertNotIn(2,CFG['candidate_gpus'])
    def test_dependency_requires_audit_and_worker_exit(self):
        from . import queue
        with tempfile.TemporaryDirectory() as tmp,patch.object(queue,'ROOT',Path(tmp)),patch.object(queue,'active_tiny',return_value=[]) as active:
            root=Path(tmp)/'results/tiny_v1';root.mkdir(parents=True)
            self.assertFalse(queue.dependency_ready())
            (root/'FROZEN.json').write_text('{}')
            atomic(root/'CORRUPTION_aggregate.json',dict(complete=True,full_raw_audit=True,completed=6750))
            atomic(root/'CORRUPTION_COMPLETE.json',dict(complete=True,scope='corruptions_only',conditions=6750,
                 fingerprint=sha(root/'FROZEN.json'),aggregate_sha256=sha(root/'CORRUPTION_aggregate.json')))
            self.assertTrue(queue.dependency_ready());active.return_value=[123];self.assertFalse(queue.dependency_ready())
            active.return_value=[];(root/'CORRUPTION_aggregate.json').write_text('{}')
            with self.assertRaises(AssertionError):queue.dependency_ready()
    def test_warmup_dropout_and_baseline_state(self):
        from . import backbone as b
        class Toy(nn.Module):
            def __init__(self):
                super().__init__();self.bn=nn.BatchNorm2d(3);self.drop=nn.Dropout(.8);self.fc=nn.Linear(3,10)
            def forward(self,x):return self.fc(self.drop(self.bn(x).mean((2,3))))
        torch.manual_seed(4);base=Toy().eval();x=torch.randn(16,3,4,4)
        with patch.object(b,'model',side_effect=lambda:copy.deepcopy(base)):
            w=b.Warmup();control=b.baseline('balanced_bn');z=w.predict(x)
            torch.testing.assert_close(z,control(x),rtol=0,atol=0);w.update(x,z)
            self.assertFalse(w.w.model.drop.training);torch.testing.assert_close(w.predict(x),control(x),rtol=0,atol=0)
            w.reset();torch.testing.assert_close(w.predict(x),z,rtol=0,atol=0)
    def test_generic_port_matches_original_equations(self):
        install_cifar();from core import AdaptiveBN
        from src.normalization import MomentBN,estimate_prior
        torch.manual_seed(8);bn=nn.BatchNorm2d(5).eval();cm=torch.randn(10,5);mom=dict(mean=cm,second=cm.square()+1)
        new=MomentBN(bn,mom,1,3);old=AdaptiveBN(bn,'bn',1,3,{'bn':mom});x=torch.randn(16,5,4,4);q=estimate_prior(torch.randn(16,10))
        old.group_size=16;old.prior=q[None];new.prior=q
        for mode in ['source','ccn','hybrid']:
            for alpha in [0.,.5]:
                old.mode=new.mode=mode;old.alpha=new.alpha=alpha
                torch.testing.assert_close(old(x),new(x),rtol=2e-5,atol=2e-5)
    def test_metrics_macro_is_not_micro(self):
        y=np.array([0,0,0,1]);p=np.array([0,0,0,0]);m=metrics(p,y)
        self.assertEqual(m['accuracy'],.75);self.assertEqual(m['balanced_accuracy'],.5)
if __name__=='__main__':
    torch.set_num_threads(2)
    assert not torch.cuda.is_available(),'Tests must be launched with CUDA_VISIBLE_DEVICES=-1'
    unittest.main()
