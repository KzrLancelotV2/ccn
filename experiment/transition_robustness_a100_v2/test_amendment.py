import unittest,tempfile
from unittest.mock import patch
from . import common as c
from .report import windows,recovery
class AmendmentTests(unittest.TestCase):
 def test_scope_and_routing(self):
  cases=c.cases();self.assertEqual(len(cases),36);self.assertEqual(len({c.case_key(j) for j in cases}),36)
  routes={c.case_key(j):[0,1,3][i%3] for i,j in enumerate(cases)}
  self.assertEqual(len(cases)*(1+len(c.CFG['corruptions'])),180)
  for j in cases:
   self.assertEqual(routes[c.case_key(dict(j,direction='forward'))],routes[c.case_key(dict(j,direction='reverse'))])
  self.assertNotIn(2,routes.values());self.assertEqual(len(c.jobs()),120)
 def test_reference_overlay_does_not_mutate_legacy(self):
  a={n:c.np.array([0,1]) for n in c.GRAD};m={'accuracy':{n:.5 for n in c.GRAD}}
  with patch.object(c.old,'control',return_value=(dict(a),m)),patch.object(c,'sha',return_value='f'),patch.object(c,'verify_reference',return_value=(c.np.array([1,1]),{'accuracy':1.})) as v:
   x,z=c.control('cifar10','clean','shuffled',101,methods=['tent'])
   self.assertEqual(v.call_count,1);self.assertEqual(z['accuracy']['tent'],1.);self.assertEqual(m['accuracy']['tent'],.5)
   c.np.testing.assert_array_equal(x['eata'],a['eata'])
 def test_missing_reference_fails_closed(self):
  with tempfile.TemporaryDirectory() as d,patch.object(c,'AMEND',c.Path(d)):
   with self.assertRaises(FileNotFoundError):c.verify_reference(c.cases()[0],'clean','f')
 def test_recovery_unchanged(self):
  y=c.np.zeros(9000,dtype=int);pred=y.copy();pred[:1280]=1
  self.assertEqual(recovery(windows(pred,y,y))['samples'],3200)
if __name__=='__main__':unittest.main()
