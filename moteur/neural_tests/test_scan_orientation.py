import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from cs_scan_orientation import estimate,estimate_frame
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

    def test_all_up_axes(self):
        rng=np.random.default_rng(42)
        body=rng.uniform(-1,1,(12000,3))*[2.2,.92,.44]
        body[:,2]-=.25
        roof=rng.uniform(-1,1,(4000,3))*[1.05,.68,.26]
        roof[:,2]+=.46
        original=np.concatenate([body,roof])
        a=.37
        yaw=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
        for i in range(3):
            p=np.roll(original@yaw.T,i,axis=1)
            rot,audit=estimate_frame(p)
            aligned=p@rot.T
            dims=np.ptp(aligned,axis=0)
            self.assertAlmostEqual(np.linalg.det(rot),1,places=6)
            self.assertGreater(dims[0]/dims[1],1.7)
            self.assertGreater(dims[1]/dims[2],1.05)
            self.assertFalse(audit['heading_verified'])
    def test_multi_axis_plane_refused(self):
        rng=np.random.default_rng(42)
        with self.assertRaises(ValueError):
            estimate_frame(rng.uniform(-1,1,(3000,3))*[5,4,.02])
