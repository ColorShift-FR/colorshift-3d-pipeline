import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from cs_models import CSPhoto,CSReconstruction,IMAGE_SIZE,GRID_SIZE,text_tokens,camera_features
from cs_curriculum import plan,silhouette_loss,robust_mesh_loss
class CurriculumTests(unittest.TestCase):
    def test_plans(self):
        for stage in ('photo','mesh'):
            options=[plan(stage,i) for i in range(6)]
            self.assertEqual(len(set(options)),6)
            self.assertTrue(all(0<lr<=5e-5 for _,lr in options))
    def test_photo_gradient(self):
        torch.set_num_threads(2);torch.manual_seed(7)
        model=CSPhoto();x=torch.full((1,4,IMAGE_SIZE,IMAGE_SIZE),-1.)
        x[:,:,35:95,20:108]=.5;x[:,3,35:95,20:108]=1.
        loss=silhouette_loss(model,x,text_tokens('synthetic shape')[None],camera_features(0,0)[None])
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters()))
    def test_mesh_gradient(self):
        torch.set_num_threads(2);torch.manual_seed(7)
        model=CSReconstruction();x=torch.rand(1,4,4,IMAGE_SIZE,IMAGE_SIZE)*2-1
        target=torch.zeros(1,GRID_SIZE,GRID_SIZE,GRID_SIZE);target[:,8:24,8:24,8:24]=1
        before=target.clone();loss=robust_mesh_loss(model,x,target);loss.backward()
        self.assertTrue(torch.isfinite(loss).item());self.assertTrue(torch.equal(before,target))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
