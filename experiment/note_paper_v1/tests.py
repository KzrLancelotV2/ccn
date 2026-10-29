"""CPU tests for scope, scientific accounting, corrupt-output rejection and memory."""
import ast,collections,types,unittest
from .common import *
from .evidence import arrays_valid,segments,READOUTS
from .report import recovery

class Tests(unittest.TestCase):
 def test_scope(self):
  js=jobs();self.assertEqual(collections.Counter(j['phase'] for j in js),{'main':2148,'correlation':16,'transition':24})
  self.assertEqual(collections.Counter(j['profile'] for j in js if j['phase']=='main'),{'cifar10_resnet20':684,'cifar100_resnet20':684,'tiny_resnet18':684,'cifar10_vgg16_bn':96})
  self.assertEqual(segments({'direction':'reverse'}),['clean','jpeg_compression','fog','defocus_blur','gaussian_noise','clean'])
 def test_generic_class_metrics_and_corrupt_output(self):
  for classes in [10,100,200]:
   y=np.arange(168)%classes;ids=np.arange(168);logits=np.full((168,classes),-10.,dtype=np.float32);logits[np.arange(168),y]=10
   occupancies=np.zeros((3,classes),dtype=np.int64);occupancies[:,0]=64
   a={n:y.copy() for n in READOUTS};a.update(labels=y,indices=ids,note_logits=logits,iabn_source_logits=logits.copy(),batch_sizes=np.array([64,64,40]),memory_occupancies=occupancies)
   m=dict(samples=168,stream_sha256=ahash(ids),labels_sha256=ahash(y),metrics={n:metrics(y,y) for n in READOUTS});arrays_valid(a,m,classes)
   a['note'][0]=(y[0]+1)%classes
   with self.assertRaises(AssertionError):arrays_valid(a,m,classes)
 def test_recovery_requires_full_consecutive_windows(self):
  y=np.zeros(2000,dtype=np.int64);pred=y.copy();reset=y.copy()
  self.assertEqual(recovery(pred,y,reset)['samples'],1920)
  pred[640:1280]=1;self.assertFalse(recovery(pred,y,reset)['recovered'])
  self.assertFalse(recovery(np.zeros(1800),np.zeros(1800),np.zeros(1800))['recovered'])
 def test_author_pbrs_more_classes_than_memory(self):
  path=ROOT/'third_party/NOTE/utils/memory.py'
  if not path.exists():path=ROOT.parent/'third_party/NOTE/utils/memory.py'
  tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PBRS')
  for k in [10,100,200]:
   ns={'conf':types.SimpleNamespace(args=types.SimpleNamespace(opt={'num_class':k})),'random':random};exec(compile(ast.Module(body=[cls],type_ignores=[]),str(path),'exec'),ns);mem=ns['PBRS'](64);random.seed(101)
   for i in range(1000):mem.add_instance([i,i%k,0,0,0])
   self.assertEqual(mem.get_occupancy(),64);self.assertEqual(len(mem.get_occupancy_per_class()),k);self.assertEqual(sum(mem.counter),1000)

if __name__=='__main__':unittest.main()
