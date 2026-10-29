import unittest
import numpy as np
from .common import matrix,correlated_order,composition,CFG

class ProtocolTests(unittest.TestCase):
    def test_bounded_unique_matrix(self):
        jobs=matrix();self.assertEqual(len(jobs),256)
        from .common import key
        self.assertEqual(len({key(j) for j in jobs}),len(jobs))
        for phase,count in [('core',960),('alpha',48),('batch',96),('correlation',48)]:
            self.assertEqual(sum(len(j['variants']) for j in jobs if j['phase']==phase),count)
        self.assertEqual(CFG['fixed']['alpha'],.5);self.assertFalse(CFG['fixed']['output_em'])
    def test_correlated_stream_exact_coverage(self):
        for k in (10,100):
            y=np.repeat(np.arange(k),90);base=np.arange(len(y))
            for delta in (1,.1):
                a=correlated_order(y,base,101,delta)
                np.testing.assert_array_equal(np.sort(a),base)
                np.testing.assert_array_equal(a,correlated_order(y,base,101,delta))
                self.assertFalse(np.array_equal(a,correlated_order(y,base,202,delta)))
                stats=composition(y[a],64)
                np.testing.assert_array_equal(stats['class_counts'],np.bincount(y))
    def test_mean_prior_matches_one_smoothed_em_step(self):
        rng=np.random.default_rng(1)
        for b in (16,40,64,128):
            p=rng.random((b,100));p/=p.sum(1,keepdims=True)
            q=(p.sum(0)+.01)/(b+1)
            np.testing.assert_allclose(q.sum(),1,atol=1e-14)
            r=p*.01;r/=r.sum(1,keepdims=True)
            np.testing.assert_allclose((r.sum(0)+.01)/(b+1),q)

if __name__=='__main__':unittest.main()
