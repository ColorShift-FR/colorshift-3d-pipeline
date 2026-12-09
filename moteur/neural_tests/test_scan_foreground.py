import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from cs_scan_foreground import ground_level,estimate_crop,vertex_inside,face_keep
class ForegroundTests(unittest.TestCase):
    def cloud(self,extra=False):
        rng=np.random.default_rng(42)
        body=rng.uniform(-1,1,(20000,3))*[2.15,.88,.42]+[0,0,.68]
        roof=rng.uniform(-1,1,(5000,3))*[.95,.65,.25]+[-.1,0,1.35]
        floor=rng.uniform(-1,1,(15000,3))*[4,3.8,0]
        a=.49;r=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        car=np.concatenate([body,roof]);car[:,:2]=car[:,:2]@r.T
        car[:,0]+=1.7
        return car,floor
    def test_isolate_ground_and_car(self):
        car,floor=self.cloud()
        crop=estimate_crop(np.concatenate([car,floor]),0.)
        self.assertGreater(vertex_inside(car,crop).mean(),.98)
        self.assertLess(vertex_inside(floor,crop).mean(),.4)
        self.assertTrue(crop['audit']['selected']['length']>3.5)
    def test_plane_estimate(self):
        x,y=np.meshgrid(np.linspace(-4,4,50),np.linspace(-4,4,50))
        p=np.stack([x.ravel(),y.ravel(),np.zeros(x.size)],1)
        t=[]
        for i in range(49):
            for j in range(49):
                k=i*50+j;t.extend([[k,k+1,k+50],[k+1,k+51,k+50]])
        floor,audit=ground_level(p,np.array(t))
        self.assertAlmostEqual(floor,0.,places=5)
        with self.assertRaises(ValueError):estimate_crop(p,floor)
    def test_multiple_candidates_rejected(self):
        car,floor=self.cloud()
        second=car+[-6,0,0]
        with self.assertRaises(ValueError):estimate_crop(np.concatenate([car,second,floor]),0.)
    def test_floor_faces_removed(self):
        car,floor=self.cloud();crop=estimate_crop(np.concatenate([car,floor]),0.)
        x,y=crop['center']
        p=np.array([[x,y,0],[x+.1,y,0],[x,y+.1,0],[x,y,.2],[x+.1,y,.2],[x,y+.1,.3]])
        self.assertEqual(face_keep(p,np.array([[0,1,2],[3,4,5]]),crop).tolist(),[False,True])
