import sys,unittest,tempfile,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from metrics import geometric,evaluate
from license_gate import verify
from run import dominates
class Checks(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(42); x=np.zeros((256,256,4),dtype=np.uint8); x[32:224,32:224,:3]=rng.integers(0,255,(192,192,3),dtype=np.uint8); x[32:224,32:224,3]=255; return x
    def test_equal_geometry(self):
        x=self.fixture(); r=geometric(x,x); self.assertEqual(r['iou'],1); self.assertEqual(r['edge_ssim'],1); self.assertEqual(r['inliers'],1)
    def test_displaced_geometry(self):
        x=self.fixture(); y=np.roll(x,25,axis=1); r=geometric(x,y); self.assertLess(r['iou'],.98); self.assertLess(r['inliers'],.85)
    def test_empty(self):
        with self.assertRaises(ValueError): geometric(np.zeros((64,64,4),np.uint8),np.zeros((64,64,4),np.uint8))
    def test_missing_views(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): evaluate(d,d,False)
    def test_license_hash(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); s=d/'source.blend'; s.write_bytes(b'fixture'); (d/'proof.txt').write_text('synthetic test only'); m=d/'license.json'; data=dict(author='test',url='test',license='CC0-1.0',sha256=hashlib.sha256(b'fixture').hexdigest(),proof='proof.txt',reviewer='test',commercial_use=True,derivatives=True,web_distribution=True,third_party_rights_reviewed=True); m.write_text(json.dumps(data)); verify(s,m); s.write_bytes(b'changed')
            with self.assertRaises(ValueError): verify(s,m)
    def test_pareto(self):
        self.assertTrue(dominates([1,2],[1,1])); self.assertFalse(dominates([2,0],[1,1])); self.assertFalse(dominates([1,1],[1,1]))
if __name__=='__main__': unittest.main()
