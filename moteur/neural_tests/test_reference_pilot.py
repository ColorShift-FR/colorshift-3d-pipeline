import sys,tempfile,unittest,json
from pathlib import Path
ENGINE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ENGINE/'scripts'),str(ENGINE)]
from cs_reference_pilot import propose,choose,ANGLES,MIRROR,LIMIT,read_pilot,MODEL,REVISION

from cs_cfv_orientation import cfv_class,quality_check,fit,head

def scores(angle=0):
    a=[.02]*8;a[angle]=.86;return a

class ReferencePilotTests(unittest.TestCase):
    def test_cfv_convention_and_mirror(self):
        # Published CFV order: front, right, back-right etc.
        self.assertEqual([cfv_class(i*45) for i in range(8)],[0,7,6,5,4,3,2,1])
        self.assertEqual(cfv_class(360),0)
        self.assertEqual(cfv_class(45),7)
        self.assertEqual(ANGLES[cfv_class(45)],19)
        self.assertEqual(ANGLES[cfv_class(315)],16)
        with self.assertRaises(ValueError):cfv_class(float('nan'))
        for i in range(8):
            r=propose(scores(i),scores(i),scores(MIRROR[i]),('pending','basic_quality_pass'),True)
            self.assertEqual(r['decision'],'pending')
            self.assertEqual(r['angle'],ANGLES[i])
        r=propose(scores(1),scores(1),scores(1),('pending','basic_quality_pass'),True)
        self.assertIsNone(r['angle'])
        self.assertFalse(r['mirror_agrees'])
    def test_reject_and_abstain(self):
        args=(scores(),scores(),scores())
        self.assertIsNone(propose(*args,('rejected','snow_obstruction'),True)['angle'])
        self.assertIsNone(propose(*args,('pending','basic_quality_pass'),False)['angle'])
        self.assertIsNone(propose(*([.125]*8,)*3,('pending','basic_quality_pass'),True)['angle'])
        with self.assertRaises(ValueError):propose([float('nan')]*8,*args[:2],('pending','basic_quality_pass'),True)
    def test_quality_separate_and_conservative(self):
        from PIL import Image
        im=Image.new('RGBA',(512,512),(100,120,130,255))
        self.assertEqual(quality_check({'title':'Snow-covered car'},im),('rejected','snow_obstruction'))
        self.assertEqual(quality_check({},im),('pending','low_resolution'))
        row={'weak_mask_quality':{'target_resolution':512,'native_crop_long_edge':512,'component_fraction':1.}}
        self.assertEqual(quality_check(row,im),('pending','blurry_or_obscured'))
    def test_identity_leakage_rejected(self):
        import torch,threading
        x=torch.zeros(8,3456);y=torch.arange(8);g=torch.arange(8)
        with self.assertRaisesRegex(ValueError,'overlap'):
            fit((x,y,g),(x,y,g),threading.Event(),lambda *a,**kw:None)
    def test_head_shape(self):
        import torch
        self.assertEqual(tuple(head()(torch.zeros(2,3456)).shape),(2,8))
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
            state=dict(phase='DOWNLOADING',selection=[dict(id=row['id'],sha256=row['sha256'],mask_sha256=row['weak_mask_sha256'])],items=[],files_done=6,files_total=7,current_file='CFV dataset')
            with patch('cs_reference_pilot.ROOT',root):
                write_report(state,{row['id']:row})
            report=(root/'local'/'apprentissage'/'reference-pilot.html').read_text(encoding='utf-8')
            self.assertIn('bmw/test',report)
            self.assertIn('0 / 1 photos',report)
            self.assertIn('6 / 7',report)
            self.assertIn('CFV dataset',report)
            self.assertIn('Analyse en attente',report)
            self.assertIn('data:image/jpeg;base64,',report)
            self.assertEqual(state['items'],[])
