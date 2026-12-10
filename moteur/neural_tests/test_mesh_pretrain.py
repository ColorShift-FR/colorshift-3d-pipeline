import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ENGINE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ENGINE/'scripts'),str(ENGINE)]
import torch
from cs_mesh_pretrain import practice

class MeshPracticeTests(unittest.TestCase):
    def test_independent_checkpoint_resume(self):
        torch.set_num_threads(2)
        views=torch.zeros(1,9,4,64,64)
        vox=torch.zeros(1,32,32,32)
        vox[:,6:26,11:21,10:22]=1
        prior={'train':[{'id':'a'},{'id':'b'}],'validation':[{'id':'c'}]}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);progress=[]
            with patch('cs_mesh_pretrain.calibrated_sample',return_value=(views,vox)) as sample:
                report=practice(root/'dataset.json',prior,root,'ds','cpu',1,6,budget=1,progress=lambda i,n:progress.append((i,n)))
                self.assertEqual(report['steps'],1)
                self.assertEqual(report['validation_count'],1)
                self.assertEqual(progress,[(1,1)])
                self.assertEqual(sample.call_args_list[0].args[1]['id'],'a')
                sample.reset_mock()
                report=practice(root/'dataset.json',prior,root,'ds','cpu',2,6,budget=1)
                self.assertEqual(report['steps'],2)
                self.assertEqual(sample.call_args_list[0].args[1]['id'],'b')
            self.assertTrue((root/'mesh9-calibrated.pt').is_file())
            self.assertFalse((root/'mesh9.pt').exists())
            self.assertFalse((root/'mesh9-working.pt').exists())
            c=torch.load(root/'mesh9-calibrated.pt',map_location='cpu',weights_only=True)
            self.assertEqual(c['stage'],'mesh_calibrated')
            self.assertEqual(c['steps'],2)
            self.assertIn('optimizer',c)
