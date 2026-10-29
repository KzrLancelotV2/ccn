"""CPU checks for the bounded scope and deterministic pretrained VGG integration."""
import copy,unittest
from unittest.mock import patch
import torch
from .common import *

class Checks(unittest.TestCase):
    def test_scope(self):
        jobs=backbone_jobs()
        self.assertEqual(len(jobs),360);self.assertEqual(len({key(j) for j in jobs}),360)
        self.assertNotIn(2,CFG['candidate_gpus'])
        self.assertEqual(CFG['backbone']['architecture'],'vgg16_bn')
    def test_source_pool_shuffle(self):
        ids=np.arange(2000);order=np.random.default_rng(1701).permutation(ids)
        np.testing.assert_array_equal(np.sort(order),ids)
        self.assertGreater(min(len(set((order[i:i+64]//200).tolist())) for i in range(0,2000,64)),1)
    def test_vgg_warmup_parity(self):
        from . import backbone as b
        from .asset import network
        torch.set_num_threads(2);base=network();x=torch.randn(4,3,32,32)
        with patch.object(b,'model',side_effect=lambda:copy.deepcopy(base)):
            w=b.Warmup();control=b.baseline('balanced_bn');z=w.predict(x)
            torch.testing.assert_close(z,control(x),rtol=0,atol=0);w.update(x,z)
            torch.testing.assert_close(w.predict(x),control(x),rtol=0,atol=0)
            self.assertTrue(all(not m.training for m in w.w.model.modules() if isinstance(m,torch.nn.Dropout)))
            w.reset();torch.testing.assert_close(w.predict(x),z,rtol=0,atol=0)
if __name__=='__main__':
    assert not torch.cuda.is_available(),'CPU-only checks'
    unittest.main()
