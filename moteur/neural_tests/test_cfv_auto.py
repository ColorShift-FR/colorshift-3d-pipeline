import sys,tempfile,unittest,json
from pathlib import Path
ENGINE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ENGINE/'scripts'))
from cs_cfv_auto import record,read_prediction,effective,attach
from cs_angle_labels import attach_labels,training_label

class CFVAutoTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.row=dict(id='commons-123',sha256='a'*64,weak_mask_sha256='b'*64,split='train',title='car')
    def tearDown(self):self.temp.cleanup()
    def write(self,folder,data):
        p=self.root/folder/(self.row['id']+'.json');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data))
    def prediction(self,angle=16,reason='basic_quality_pass',decision='pending',qualified=True):
        d=record(self.row,dict(angle=angle,decision=decision,reason=reason),qualified)
        self.write('cfv-auto',d);return d
    def test_training_label_and_quality(self):
        self.assertEqual(self.prediction()['decision'],'accepted')
        rows=attach(attach_labels([self.row],self.root/'angle-labels'),self.root)
        self.assertEqual(training_label(rows[0]),16)
        self.assertIsNone(rows[0]['angle_index'])
        val={**self.row,'split':'validation'}
        self.assertEqual(attach([val],self.root),[val])
        self.assertIsNone(training_label(val))
    def test_manual_overrides_and_explicit_clear(self):
        self.prediction()
        self.write('angle-labels',dict(id=self.row['id'],sha256=self.row['sha256'],angle=15))
        rows=attach(attach_labels([self.row],self.root/'angle-labels'),self.root)
        self.assertEqual(training_label(rows[0]),15)
        self.write('angle-labels',dict(id=self.row['id'],sha256=self.row['sha256'],angle=None))
        self.assertIsNone(training_label(attach(attach_labels([self.row],self.root/'angle-labels'),self.root)[0]))
        self.write('reviews',dict(id=self.row['id'],sha256=self.row['sha256'],decision='rejected'))
        self.assertEqual(attach([self.row],self.root),[])
    def test_reversible_quality_exclusion(self):
        self.prediction(angle=None,decision='rejected',reason='snow_obstruction')
        self.assertEqual(attach([self.row],self.root),[])
        self.write('reviews',dict(id=self.row['id'],sha256=self.row['sha256'],decision='accepted'))
        self.assertEqual(len(attach([self.row],self.root)),1)
    def test_hash_and_abstention(self):
        self.prediction()
        self.assertEqual(read_prediction(self.root/'cfv-auto',{**self.row,'weak_mask_sha256':'c'*64}),{})
        self.assertEqual(self.prediction(qualified=False)['decision'],'pending')
        self.assertIsNone(self.prediction(qualified=False)['angle'])
        self.assertIsNone(record({**self.row,'title':'car top view'},dict(angle=16,decision='pending',reason='basic_quality_pass'),True)['angle'])
