import unittest
from .common import *

class ProtocolTests(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(len(jobs()),48);self.assertEqual(len({key(j) for j in jobs()}),48)
        self.assertEqual(N%64,0);self.assertFalse(CFG['execution']['local_gpu']);self.assertNotIn(2,CFG['execution']['gpus'])
    def test_realistic_pool_and_mass(self):
        for k in [10,100]:
            y=np.repeat(np.arange(k),10000//k);base=np.concatenate([np.flatnonzero(y==c)[:9000//k] for c in range(k)])
            for s in CFG['seeds']:
                a=construct(y,base,s);self.assertEqual(len(np.unique(a['indices'])),6720)
                for phase,mass in enumerate([.8,.2,.8]):
                    self.assertEqual(a['phase_class_counts'][phase,a['group_A']].sum(),int(N*mass))
                    np.testing.assert_array_equal(np.bincount(a['labels'][phase],minlength=k),a['phase_class_counts'][phase])
                    self.assertTrue(np.all(a['phase_class_counts'][phase]>0))
                np.testing.assert_array_equal(a['indices'],construct(y,base,s)['indices'])
    def test_counterfactual_metrics(self):
        y=np.tile(np.arange(N)%10,(3,1));a={'labels':y,'continuous_ccn':y.copy(),'reset_ccn':y.copy()}
        a['reset_ccn'][1]=(y[1]+1)%10;m=measurements(a,['ccn'])['ccn']
        self.assertEqual(m[0]['difference_pp'],0);self.assertEqual(m[1]['difference_pp'],100)
        self.assertEqual(len(m[2]['windows']),7)
    def test_exhaustion_rejected(self):
        y=np.repeat(np.arange(10),10)
        with self.assertRaises(AssertionError):construct(y,np.arange(len(y)),101)

if __name__=='__main__':unittest.main()
