import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from cs_v3_models import PhotoV3,MeshV3,all_views,cameras,photo_loss,VIEWS20
from cs_v3_catalog import build,search
class V3Tests(unittest.TestCase):
    def test_reference_to_twenty_to_mesh(self):
        torch.set_num_threads(2);torch.manual_seed(7)
        p=PhotoV3();refs=torch.rand(1,2,3,128,128)*2-1
        pred=p(refs,cameras('cpu')[None,:2]);loss=photo_loss(pred,torch.zeros_like(pred));loss.backward()
        self.assertTrue(torch.isfinite(loss))
        with torch.no_grad():
            p.eval();a=all_views(p,refs);b=all_views(p,torch.zeros_like(refs))
            self.assertEqual(a.shape,(1,20,4,128,128));self.assertFalse(torch.allclose(a,b))
            self.assertEqual(MeshV3()(a).shape,(1,32,32,32))
            self.assertEqual(all_views(p,refs[:,:1]).shape,a.shape)
    def test_empty_index_no_false_match(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);db=root/'index.sqlite'
            self.assertEqual(build(db,root/'missing.json',root/'missing',False)['references'],0)
            self.assertEqual(search('BMW M3',db),([],[]))
