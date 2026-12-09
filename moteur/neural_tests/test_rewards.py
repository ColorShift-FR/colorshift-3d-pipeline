import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from cs_rewards import photo_points,shape_points,accept
class RewardTests(unittest.TestCase):
    def test_perfect_and_empty(self):
        target=torch.zeros(4,16,16);target[:,4:12,4:12]=1
        self.assertAlmostEqual(photo_points(target,target),100)
        self.assertEqual(photo_points(torch.zeros_like(target),target),0)
        v=torch.zeros(8,8,8);v[2:6,2:6,2:6]=1
        self.assertAlmostEqual(shape_points(v,v),100)
        self.assertEqual(shape_points(torch.zeros_like(v),v),0)
    def test_selection_rejects_regressions(self):
        old={'photo':20.,'mesh_reference':40.,'mesh_generated':30.}
        self.assertTrue(accept(old,{**old,'photo':21.},'photo'))
        self.assertFalse(accept(old,{**old,'photo':19.},'photo'))
        self.assertFalse(accept(old,{**old,'photo':21.,'mesh_generated':29.},'photo'))
        self.assertTrue(accept(old,{**old,'mesh_generated':31.},'mesh'))
        self.assertFalse(accept(old,old,'mesh'))
