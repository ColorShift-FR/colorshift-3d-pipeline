import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reference_gate import seal,verify_reference
class ReferenceTests(unittest.TestCase):
    def fixture(self,d):
        d=Path(d); source=d/'source.blend'; source.write_bytes(b'fake geometry for unit test')
        lic=d/'license.json'; lic.write_text('{}')
        photo=d/'photo'; photo.mkdir(); (photo/'cameras.json').write_text('{}')
        rows=[]
        for i in range(24):
            name=f'{i:02d}.png'; (photo/name).write_bytes(bytes([i]))
            rows.append(dict(image=name,iou=.99,edge_ssim=.95,inliers=.9,dino=.95,matches=15,lpips=.01,**{'pass':True}))
        return photo,source,lic,rows
    def test_reference_bound_to_source(self):
        with tempfile.TemporaryDirectory() as d:
            photo,source,lic,rows=self.fixture(d); seal(photo,source,lic,rows); verify_reference(photo,source,lic)
            source.write_bytes(b'changed')
            with self.assertRaises(ValueError): verify_reference(photo,source,lic)
    def test_modified_photo_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            photo,source,lic,rows=self.fixture(d); seal(photo,source,lic,rows); (photo/'00.png').write_bytes(b'changed')
            with self.assertRaises(ValueError): verify_reference(photo,source,lic)
    def test_low_metric_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            photo,source,lic,rows=self.fixture(d); rows[0]['iou']=.5
            with self.assertRaises(ValueError): seal(photo,source,lic,rows)
if __name__=='__main__': unittest.main()
