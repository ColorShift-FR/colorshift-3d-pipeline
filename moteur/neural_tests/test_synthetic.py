import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_synthetic import build,geometry,render
from cs_dataset import load_manifest,VehicleDataset
from cs_models import VIEWS
class SyntheticTests(unittest.TestCase):
    def test_build_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            p=build(Path(d),12,size=24)
            rows=load_manifest(p)['samples']
            self.assertEqual(len(rows),12)
            self.assertEqual({r['split'] for r in rows},{'train','validation','test'})
            photo=VehicleDataset(p,rows,'train','photo')[0]
            mesh=VehicleDataset(p,rows,'train','mesh')[0]
            self.assertEqual(tuple(photo[0].shape),(4,128,128))
            self.assertEqual(tuple(mesh[0].shape),(4,4,128,128))
            self.assertEqual(tuple(mesh[1].shape),(32,32,32))
            self.assertEqual(build(Path(d),12,size=24),p)
    def test_views_are_nonempty_and_different(self):
        lab=geometry('suv',17)
        a=render(lab,*VIEWS[0],size=32);b=render(lab,90,0,size=32)
        self.assertGreater(a.getchannel('A').getextrema()[1],0)
        self.assertNotEqual(a.tobytes(),b.tobytes())
