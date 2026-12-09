import sys,unittest,sqlite3,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_random_references import random_candidates,split_for,model_group
from cs_cleanup_detector import person_near_vehicle
from cs_v4_auto import reference_path
from cs_carimages import photo_extension
class ValidationPriorityTests(unittest.TestCase):
    def test_priority_distinct_unseen_models(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'index.sqlite'
            rows=[(str(i),f'make/model{i//2}/v{i%2}',f'car{i}.jpg') for i in range(500)]
            with sqlite3.connect(db) as c:
                c.execute('CREATE TABLE photos (id TEXT, group_id TEXT, filename TEXT)')
                c.executemany('INSERT INTO photos VALUES (?,?,?)',rows)
            old=next(model_group(g) for _,g,_ in rows if split_for(g)=='validation')
            picked=random_candidates(db,set(),42,limit=8,per_group=3,priority='validation',known_groups={old})
            self.assertEqual(len(picked),8)
            self.assertEqual(len({model_group(r['group_id']) for r in picked}),8)
            self.assertTrue(all(split_for(r['group_id'])=='validation' and model_group(r['group_id'])!=old for r in picked))
    def test_person_near_crop(self):
        box=[.2,.3,.7,.8]
        self.assertFalse(person_near_vehicle(box,[[.85,.1,.95,.8]]))
        self.assertTrue(person_near_vehicle(box,[[.5,.1,.65,.7]]))
        self.assertTrue(person_near_vehicle(box,[[.71,.1,.8,.7]]))
    def test_masked_reference(self):
        r={'path':'source.jpg','target':'crop.png','use_masked_reference':True}
        self.assertEqual(reference_path(r),Path('crop.png'))
        r['use_masked_reference']=False
        self.assertEqual(reference_path(r),Path('source.jpg'))
    def test_mpo_primary_only(self):
        class FakeMPO:format='MPO';n_frames=2
        self.assertEqual(photo_extension(FakeMPO(),True),'.mpo')
        self.assertIsNone(photo_extension(FakeMPO(),False))
