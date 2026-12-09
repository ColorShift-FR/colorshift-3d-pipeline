import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from cs_scan_orientation import estimate
class OrientationTests(unittest.TestCase):
    def test_long_axis(self):
        rng=np.random.default_rng(42)
        p=rng.uniform(-1,1,(20000,3))*[2.2,.9,.7]
        a=.72;r=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        p[:,:2]=p[:,:2]@r.T
        angle,dims=estimate(p)
        self.assertAlmostEqual(abs(np.cos(angle+a)),1,places=2)
        self.assertGreater(dims[0],dims[1])
    def test_ground_plane_refused(self):
        rng=np.random.default_rng(42)
        p=rng.uniform(-1,1,(2000,3))*[5,4,.02]
        with self.assertRaises(ValueError):estimate(p)
    def test_cube_refused(self):
        rng=np.random.default_rng(42)
        with self.assertRaises(ValueError):estimate(rng.uniform(-1,1,(2000,3)))
