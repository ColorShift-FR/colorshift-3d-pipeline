import sys,tempfile,unittest,json
from pathlib import Path
ENGINE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ENGINE/'scripts'),str(ENGINE)]
from cs_reference_pilot import propose,choose,ANGLES,MIRROR,LIMIT,read_pilot,MODEL,REVISION

def scores(angle=0,quality=0):
    a=[-3.]*15;a[angle]=3.;a[9+quality]=3.;return a

class ReferencePilotTests(unittest.TestCase):
    def test_quality_and_mirrored_angle(self):
        for i in range(9):
            r=propose(scores(i),scores(i),scores(MIRROR[i]))
            self.assertEqual(r['decision'],'accepted')
            self.assertEqual(r['angle'],ANGLES[i])
        r=propose(scores(1),scores(1),scores(1))
        self.assertEqual(r['decision'],'accepted')
        self.assertIsNone(r['angle'])
        self.assertFalse(r['mirror_agrees'])
    def test_reject_and_abstain(self):
        self.assertEqual(propose(scores(0,1),scores(),scores())['decision'],'rejected')
        self.assertIsNone(propose(scores(0,1),scores(),scores())['angle'])
        a=scores();a[10]=2.9
        self.assertEqual(propose(a,scores(),scores())['decision'],'pending')
        a=scores();a[1]=2.9
        self.assertIsNone(propose(scores(),a,scores())['angle'])
        with self.assertRaises(ValueError):propose([float('nan')]*15,scores(),scores())
    def test_bounded_sample_excludes_manual_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);reviews=root/'reviews';reviews.mkdir()
            rows=[dict(id='commons-'+str(i+1),sha256='a'*64,group='model/'+str(i%20)) for i in range(100)]
            p=reviews/'commons-1.json';p.write_text(json.dumps({'decision':'rejected'}))
            old=p.read_bytes()
            selected=choose(rows,reviews,root/'angles')
            self.assertEqual(len(selected),LIMIT)
            self.assertEqual(len({r['group'] for r in selected}),LIMIT)
            self.assertNotIn('commons-1',{r['id'] for r in selected})
            self.assertEqual(p.read_bytes(),old)
            self.assertFalse((root/'angles').exists())
    def test_model_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'pilot.json'
            p.write_text(json.dumps({'schema':1,'model':MODEL,'revision':'wrong','items':[]}))
            self.assertEqual(read_pilot(p),{})
            p.write_text(json.dumps({'schema':1,'model':MODEL,'revision':REVISION,'items':[]}))
            self.assertEqual(read_pilot(p)['items'],[])
