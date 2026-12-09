import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_real_observation import balanced_rows,observation_batch,row_key
from cs_training_dashboard import sanitize
class ObservationReplayTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id=str(i),sha256='a'*64,group='A' if i<8 else 'B',split='train') for i in range(10)]
    def test_group_balance(self):
        rows=balanced_rows(self.rows,4,1)
        self.assertEqual(len(rows),4)
        self.assertEqual({r['group'] for r in rows},{'A','B'})
        self.assertEqual(rows,balanced_rows(self.rows,4,1))
    def test_replay_after_all_seen(self):
        seen={row_key(r) for r in self.rows}
        new,old=observation_batch(self.rows,seen,4,2)
        self.assertEqual(new,[])
        self.assertEqual(len(old),4)
        self.assertEqual({r['group'] for r in old},{'A','B'})
    def test_new_and_replay_disjoint(self):
        seen={row_key(r) for r in self.rows[:5]}
        new,old=observation_batch(self.rows,seen,4,3)
        self.assertEqual(len(new),4)
        self.assertEqual(len(old),4)
        self.assertFalse({row_key(r) for r in new}&{row_key(r) for r in old})
    def test_dashboard_fields(self):
        self.assertEqual(sanitize(dict(focus='photo',observation='REHEARSAL',observation_pass=3,observation_mode='REHEARSAL')),dict(focus='photo',observation='REHEARSAL',observation_pass=3,observation_mode='REHEARSAL'))
