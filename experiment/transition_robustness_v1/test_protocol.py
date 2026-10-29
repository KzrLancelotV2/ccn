import unittest
import numpy as np
from .common import *
from .report import windows,recovery
class ProtocolTests(unittest.TestCase):
    def test_matrix(self):
        js=jobs();self.assertEqual(len(js),120);self.assertEqual(len({key(j) for j in js}),120)
        self.assertEqual(len({tuple(j[k] for k in ['dataset','regime','seed','direction']) for j in js}),24)
        for direction in CFG['directions']:
            ss=segments(direction);self.assertEqual(ss[0],ss[-1]);self.assertEqual(set(ss[1:-1]),set(CFG['corruptions']))
    def test_recovery(self):
        y=np.zeros(9000,dtype=int);ref=y.copy();p=y.copy();p[:1280]=1
        ws=windows(p,y,ref);r=recovery(ws)
        self.assertEqual(r['samples'],3200);self.assertEqual(r['batches'],50)
        self.assertFalse(recovery(windows(np.ones_like(y),y,ref))['recovered'])
        self.assertEqual(recovery(windows(y,y,ref))['batches'],30)
        self.assertFalse(ws[-1]['full_window']);self.assertEqual(ws[-1]['end_sample'],9000)
    def test_label_invariance_of_gap(self):
        y=np.arange(9000)%10;p=y.copy();p[::2]=(p[::2]+1)%10
        self.assertTrue(all(w['gap_pp']==0 for w in windows(p,y,p)))
if __name__=='__main__':unittest.main()
