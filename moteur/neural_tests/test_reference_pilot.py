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
    def test_selected_photos_visible_before_teacher_load(self):
        from unittest.mock import patch
        from PIL import Image
        from cs_reference_pilot import write_report
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);im=root/'car.png'
            Image.new('RGBA',(64,64),(100,120,130,255)).save(im)
            row=dict(id='commons-123',sha256='a'*64,weak_mask_sha256='b'*64,group='bmw/test',title='Example',path=str(im),target=str(im))
            state=dict(phase='DOWNLOADING',selection=[dict(id=row['id'],sha256=row['sha256'],mask_sha256=row['weak_mask_sha256'])],items=[],files_done=6,current_file='model.safetensors')
            with patch('cs_reference_pilot.ROOT',root):
                write_report(state,{row['id']:row})
            report=(root/'local'/'apprentissage'/'reference-pilot.html').read_text(encoding='utf-8')
            self.assertIn('bmw/test',report)
            self.assertIn('0 / 1 photos',report)
            self.assertIn('6 / 7',report)
            self.assertIn('model.safetensors',report)
            self.assertIn('Analyse en attente',report)
            self.assertIn('data:image/jpeg;base64,',report)
            self.assertEqual(state['items'],[])
