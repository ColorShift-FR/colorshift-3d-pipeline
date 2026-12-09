import sys,json,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from vehicle_profile import load,check_dimensions,slug
from vehicle_catalog import create_request,resolve
class VehicleProfileTests(unittest.TestCase):
    def write(self,root,name,dims,wheels,axles,roles):
        p=Path(root)/'profile.json';p.write_text(json.dumps(dict(schema=1,name=name,dimension_source='synthetic unit test',dimensions_m=dict(zip(('length','width','height','wheelbase'),dims)),wheels=wheels,axles=axles,materials=roles)));return p
    def test_multiple_topologies(self):
        for name,dims,wheels,axles in [
            ('Compact test',[3.8,1.7,1.5,2.4],['FL','FR','RL','RR'],[['FL','FR'],['RL','RR']]),
            ('Motorcycle test',[2.2,.8,1.2,1.4],['F','R'],[['F'],['R']]),
            ('Three axle truck test',[9,2.5,3.8,6],['FL','FR','ML','MR','RL','RR'],[['FL','FR'],['ML','MR'],['RL','RR']])]:
            with tempfile.TemporaryDirectory() as d:
                p=load(self.write(d,name,dims,wheels,axles,['BodyPaint','Tire','RimPaint']))
                self.assertEqual(check_dimensions(dims,p),dims)
                bad=dims.copy();bad[0]*=1.02
                with self.assertRaises(ValueError):check_dimensions(bad,p)
    def test_wrong_axle_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.write(d,'Bad',[4,2,1,2],['F','R'],[['F'],['F']],['BodyPaint','Tire','RimPaint'])
            with self.assertRaises(ValueError):load(p)
    def test_unknown_vehicle_not_substituted(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=create_request('Ford Mustang 1967',root);b=create_request('Ford Mustang 2024',root)
            self.assertNotEqual(a,b);self.assertIsNone(resolve('Ford Mustang 1967',root));self.assertTrue((a/'request.json').is_file())
            self.assertNotIn('/',slug('../model'))
