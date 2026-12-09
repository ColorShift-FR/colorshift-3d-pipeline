import sys,unittest,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from cs_v4_models import cameras,pose_features
from photo.network_v5 import PhotoV5,all_views
from photo.losses_v5 import appearance,angle_loss,view_quality,target_quality
from photo.data_v5 import exercises,reference
from cs_v5_train import ready,METRICS_VERSION
class PhotoV5Tests(unittest.TestCase):
    def test_native_forward_backward_and_pose(self):
        torch.set_num_threads(2);torch.manual_seed(4)
        m=PhotoV5();r=torch.rand(1,2,3,256,256)*2-1
        p=torch.stack([pose_features((0,0)),pose_features((180,0))])[None]
        pred=m(r,cameras('cpu')[None,:2],p)[0]
        self.assertEqual(pred.shape,(2,4,256,256))
        t=torch.zeros(2,4,128,128);t[:,3]=1
        l=appearance(pred,t)+angle_loss(pred,t);l.backward()
        self.assertTrue(torch.isfinite(l))
        self.assertGreater(float(m.camera_seed.weight.grad.abs().sum()),0)
        self.assertFalse(torch.allclose(pred[0],pred[1]))
        with torch.no_grad():self.assertEqual(all_views(m,r,p,resolution=128).shape,(1,20,4,128,128))
    def test_collapsed_views_rejected(self):
        v=torch.full((20,4,128,128),-1.);v[:,:,30:90,20:108]=.6
        self.assertFalse(view_quality(v)['passed'])
        self.assertFalse(ready(dict(heldout_groups=2,heldout_loss=.2,passed_fraction=1,diversity=.001,detail=.08)))
    def test_excluded_target_and_split(self):
        rows=[dict(group='a/b/v1',split='train',sha256=str(i),path=str(i)) for i in range(7)]
        rows+=[dict(group='a/b/v1',split='validation',sha256='v',path='v')]
        ex=exercises(rows,'train',42)
        self.assertTrue(ex)
        for refs,target,held in ex:
            self.assertTrue(held);self.assertLessEqual(len(refs),5)
            self.assertTrue(all(x['sha256']!=target['sha256'] and x['split']==target['split'] for x in refs))
        self.assertEqual(exercises(rows,'validation',42),[])
    def test_reference_composite(self):
        x=torch.full((4,2,2),-1.)
        self.assertTrue(torch.equal(reference(x),torch.zeros(3,2,2)))
    def test_texture_and_real_validation(self):
        target=torch.full((1,4,64,64),-1.)
        target[:,3,12:52,8:56]=1.
        target[:,:3,12:52,8:56]=0.
        target[:,:3,12:52,8:56:2]=.8
        flat=target.clone();flat[:,:3,12:52,8:56]=.4
        self.assertGreater(float(appearance(flat,target)),float(appearance(target,target)))
        self.assertAlmostEqual(target_quality(target,target)['iou'],1.)
        self.assertLess(target_quality(flat,target)['texture_ratio'],.1)
        m=dict(metrics_version=METRICS_VERSION,heldout_groups=2,heldout_loss=.2,
               passed_fraction=1.,diversity=.08,detail=.04,iou=.8,rgb_error=.1,
               texture_ratio=1.,lpips=.2,dino=.85)
        self.assertTrue(ready(m))
        for key,value in [('lpips',None),('dino',.5),('iou',.5),('texture_ratio',.1),('metrics_version',1)]:
            self.assertFalse(ready({**m,key:value}))
