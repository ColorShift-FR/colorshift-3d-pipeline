import sys,tempfile,unittest,random,json
from pathlib import Path
ENGINE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ENGINE/'scripts'),str(ENGINE)]
import torch
import torch.nn.functional as F
from photo.appearance_transfer import AppearanceTransfer
from photo.losses_v5 import photographic_components,photographic_loss,paired_view_structure
from photo.network_v5 import PhotoV5
from photo.data_v5 import quality_weight
from photo.views9 import cameras9
from cs_v4_models import pose_features

class QualityV15(unittest.TestCase):
    def test_blur_deficit_structure_and_noise(self):
        target=torch.zeros(1,4,128,128);target[:,3]=1
        target[:,:3,20:48,20:108]=-.6
        target[:,:3,88:112,16:40]=-.8
        target[:,:3,88:112,88:112]=-.8
        target[:,:3,50:82,::4]=.7
        blurred=F.avg_pool2d(target,9,1,4,count_include_pad=False)
        torch.manual_seed(4)
        noisy=target.clone();noisy[:,:3]=(noisy[:,:3]+.25*torch.randn_like(noisy[:,:3])).clamp(-1,1)
        self.assertAlmostEqual(float(photographic_loss(target,target)),0.,places=6)
        sharp,structure,deficit=photographic_components(blurred,target)
        self.assertGreater(float(sharp),.02)
        self.assertGreater(float(structure),0.)
        self.assertGreater(float(deficit),.01)
        self.assertGreater(float(photographic_loss(noisy,target)),0.)
        blurred.requires_grad_(True)
        photographic_loss(blurred,target).backward()
        self.assertTrue(torch.isfinite(blurred.grad).all())
        self.assertGreater(float(blurred.grad.abs().sum()),0.)
    def test_spatial_transfer_zero_initial_residual_and_gradients(self):
        torch.set_num_threads(2)
        module=AppearanceTransfer()
        layout=torch.randn(1,3,64,32,32)
        refs=torch.randn(1,2,64,32,32)
        out=module(layout,refs)
        self.assertEqual(out.shape,layout.shape)
        self.assertEqual(float(out.abs().sum()),0.)
        F.mse_loss(out,layout).backward()
        self.assertGreater(float(module.output.weight.grad.abs().sum()),0.)
        with torch.no_grad():module.output.weight.add_(.01*torch.randn_like(module.output.weight))
        self.assertFalse(torch.allclose(module(layout,refs),module(layout,refs.flip(-1))))
    def test_v14_checkpoint_compatible_and_shared_observed_novel_transfer(self):
        torch.set_num_threads(2)
        model=PhotoV5(expert=True)
        old={k:v for k,v in model.state_dict().items() if not k.startswith('appearance_transfer.')}
        self.assertTrue(model.load_compatible(old))
        image=torch.rand(1,3,128,128)
        model.reconstruct_observed(image,resolution=256).square().mean().backward()
        self.assertGreater(float(model.appearance_transfer.output.weight.grad.abs().sum()),0.)
        model.zero_grad(set_to_none=True)
        poses=pose_features(None,True)[None,None]
        model(image[:,None],cameras9('cpu')[:1][None],poses,resolution=256).square().mean().backward()
        self.assertGreater(float(model.appearance_transfer.output.weight.grad.abs().sum()),0.)
    def test_paired_views_not_forced_identical(self):
        a=torch.zeros(3,4,64,64);a[1,:,20:40,20:40]=1;a[2,:,10:30,30:50]=1
        self.assertEqual(float(paired_view_structure(a,a)),0.)
        self.assertGreater(float(paired_view_structure(a.flip(0),a)),0.)
    def test_review_weight_requires_matching_hash(self):
        row={'id':'commons-123','sha256':'a'*64,'weak_mask_quality':{'target_resolution':512}}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'commons-123.json';baseline=quality_weight(row,root)
            p.write_text(json.dumps({'id':row['id'],'sha256':'b'*64,'decision':'accepted'}))
            self.assertEqual(quality_weight(row,root),baseline)
            p.write_text(json.dumps({'id':row['id'],'sha256':row['sha256'],'decision':'accepted'}))
            self.assertGreater(quality_weight(row,root),baseline)
