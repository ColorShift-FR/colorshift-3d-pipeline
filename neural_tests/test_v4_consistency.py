import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from cs_v4_quality import projected_mask,check_consistency
from cs_v3_models import VIEWS20
class ConsistencyTests(unittest.TestCase):
    def test_exact_projection_and_wrong_shape(self):
        vox=np.zeros((32,32,32),dtype=np.float32);vox[4:28,10:22,9:23]=1
        images=np.zeros((20,4,64,64),dtype=np.float32)
        for i,(az,el) in enumerate(VIEWS20):images[i,3]=projected_mask(vox,az,el)*2-1
        result=check_consistency(vox,images)
        self.assertTrue(result['passed']);self.assertAlmostEqual(result['mean_iou'],1)
        self.assertFalse(check_consistency(np.roll(vox,12,axis=1),images)['passed'])
