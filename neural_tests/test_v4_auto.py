import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_v4_auto import accepted,diverse,reference_set
class AutoTrainingTests(unittest.TestCase):
    def test_candidate_keeps_prior_and_improves_real(self):
        old={'photo':80.,'mesh_reference':85.,'mesh_generated':75.}
        real={'photo_visible_loss':.5,'mesh_silhouette_loss':.4}
        better={'photo_visible_loss':.48,'mesh_silhouette_loss':.39}
        self.assertTrue(accepted(old,old,real,better))
        self.assertFalse(accepted(old,dict(old,mesh_generated=70.),real,better))
        self.assertFalse(accepted(old,old,real,real))
        self.assertFalse(accepted(old,old,real,dict(better,photo_visible_loss=float('nan'))))
        self.assertFalse(accepted(old,old,None,better))
    def test_diverse_never_mixes_splits_or_generations(self):
        rows=[{'group':'a/b/v1','split':'train'},{'group':'a/b/v2','split':'train'},{'group':'a/c/v1','split':'train'},{'group':'a/d/v1','split':'validation'}]
        self.assertEqual(len(diverse(rows,'train',8,3)),2)
        self.assertEqual(diverse(rows,'validation',8),[rows[3]])

    def test_reference_limit_and_generation(self):
        rows=[{'group':'a/b/v1','split':'train','path':str(i)} for i in range(8)]
        other={'group':'a/b/v2','split':'train','path':'other'}
        result=reference_set(rows[0],[other]+rows)
        self.assertEqual(len(result),5);self.assertEqual(result[0],rows[0]);self.assertNotIn(other,result)
