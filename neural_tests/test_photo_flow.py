import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from cs_models import text_tokens
from cs_photo_flow import CSPhotoFlow,flow_loss,generate,visual_distance,SIZE
class PhotoFlowTests(unittest.TestCase):
    def test_training_and_generation(self):
        torch.set_num_threads(2);torch.manual_seed(7)
        model=CSPhotoFlow()
        tokens=text_tokens('test car')[None]
        images=torch.rand(1,4,128,128)*2-1
        loss=flow_loss(model,images,tokens)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(model.global_context[1].weight.grad.abs().sum().item(),0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        model.eval()
        a=generate(model,tokens,11,steps=2);b=generate(model,tokens,11,steps=2)
        self.assertEqual(a.shape,(1,3,SIZE,SIZE))
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(((a>=0)&(a<=1)).all())
    def test_visual_proxy(self):
        torch.manual_seed(7)
        target=torch.zeros(2,3,SIZE,SIZE);target[:,:,20:44,8:56]=.7
        self.assertAlmostEqual(visual_distance(target,target),0,places=6)
        self.assertGreater(visual_distance(torch.rand_like(target),target),.05)
