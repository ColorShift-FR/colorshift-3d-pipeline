import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
from cs_training_preview import init_preview,publish_preview,surface
class FakePhoto(torch.nn.Module):
    def encode(self,refs,poses):return torch.zeros((1,1))
    def decode(self,z,poses):
        out=torch.full((1,len(poses[0]),4,128,128),-1.)
        out[:,:,:,38:90,30:98]=.6
        return out
class FakeMesh(torch.nn.Module):
    def forward(self,views):
        assert views.shape[1]==20
        vox=torch.full((1,32,32,32),-6.)
        vox[:,5:27,10:22,9:23]=6.
        return vox
class PreviewTests(unittest.TestCase):
    def test_gallery_and_glb(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);init_preview(root,False)
            publish_preview(FakePhoto(),FakeMesh(),torch.zeros(1,5,3,128,128),torch.zeros(1,5,6),'Test','Rejected candidate',out=root)
            html=(root/'index.html').read_text(encoding='utf-8')
            self.assertEqual(html.count('<figure>'),25)
            self.assertIn('Rejected candidate',html)
            self.assertIn('id="geometry"',html)
            self.assertEqual((root/'brouillon.glb').read_bytes()[:4],b'glTF')
            self.assertIsNone(surface(np.zeros((32,32,32))))
            with self.assertRaises(ValueError):publish_preview(FakePhoto(),FakeMesh(),torch.zeros(1,6,3,128,128),torch.zeros(1,6,6),'Test','Too many',out=root)
