import sys,tempfile,unittest,random
from pathlib import Path
ENGINE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ENGINE/'scripts'),str(ENGINE)]
import torch
import torch.nn.functional as F
from cs_quality_restart import restart_once,MARKER
from photo.network_v5 import PhotoV5
from photo.losses_v5 import detail_fidelity
from photo.refine_2k import patch_loss,render_2k
from photo.views9 import cameras9
from cs_v4_models import pose_features

class V14Quality(unittest.TestCase):
    def test_restart_archives_once_and_preserves_corpus(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);w=root/'weights';p=root/'preview';w.mkdir();p.mkdir()
            for name in ('working.pt','photo.pt','mesh9.pt','mesh9-working.pt','report.json','mesh9-calibrated.pt'):
                (w/name).write_text(name)
            (p/'index.html').write_text('old gallery')
            (root/'teachers.npz').write_bytes(b'knowledge')
            self.assertTrue(restart_once(w,p))
            for name in ('working.pt','photo.pt','mesh9.pt','mesh9-working.pt','report.json'):
                self.assertFalse((w/name).exists())
                self.assertEqual((w/'pre-v14'/name).read_text(),name)
            self.assertTrue((w/'mesh9-calibrated.pt').is_file())
            self.assertTrue((root/'teachers.npz').is_file())
            self.assertTrue((w/MARKER).is_file())
            self.assertFalse((p/'index.html').exists())
            (w/'working.pt').write_text('new')
            self.assertFalse(restart_once(w,p))
            self.assertEqual((w/'working.pt').read_text(),'new')
    def test_sharp_target_beats_blur_and_noise(self):
        target=torch.zeros(1,4,128,128);target[:,3]=1
        target[:,:3,:,::4]=.7
        blur=F.avg_pool2d(target,5,1,2,count_include_pad=False)
        noisy=target.clone();torch.manual_seed(4)
        noisy[:,:3]=(noisy[:,:3]+.25*torch.randn_like(noisy[:,:3])).clamp(-1,1)
        self.assertAlmostEqual(float(detail_fidelity(target,target)),0.)
        self.assertGreater(float(detail_fidelity(blur,target)),.05)
        self.assertGreater(float(detail_fidelity(noisy,target)),.05)
    def test_native_512_observed_and_novel_gradients(self):
        torch.set_num_threads(2)
        model=PhotoV5(expert=True)
        im=torch.rand(1,3,128,128)
        out=model.reconstruct_observed(im,resolution=512)
        self.assertEqual(tuple(out.shape),(1,4,512,512))
        out.square().mean().backward()
        self.assertGreater(float(model.native_head[-1].weight.grad.abs().sum()),0.)
        model.zero_grad(set_to_none=True)
        poses=pose_features(None,True)[None,None]
        output=model(im[:,None],cameras9('cpu')[:1][None],poses,resolution=512)
        self.assertEqual(tuple(output.shape),(1,1,4,512,512))
        output.square().mean().backward()
        self.assertGreater(float(model.native_head[-1].weight.grad.abs().sum()),0.)
    def test_native_512_refines_to_2k_and_skips_first_stage(self):
        torch.set_num_threads(2)
        model=PhotoV5()
        base=torch.zeros(1,4,512,512,requires_grad=True)
        target=torch.zeros(4,2048,2048);target[3]=.8;target[:3,::4]=.4
        pose=cameras9('cpu')[:1]
        loss,level=patch_loss(model,base,pose,target,random.Random(1),joint=True,patches=1,full_512=True)
        self.assertEqual(level,3)
        loss.backward()
        self.assertGreater(float(base.grad.abs().sum()),0.)
        self.assertIsNone(model.hr_stages[0].net[-1].weight.grad)
        self.assertGreater(float(model.hr_stages[2].net[-1].weight.grad.abs().sum()),0.)
        self.assertEqual(tuple(render_2k(model,base.detach(),pose,tile=64).shape),(4,2048,2048))
