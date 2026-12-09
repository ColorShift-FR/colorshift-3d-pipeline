import sys,unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from PIL import Image,ImageFilter
from cs_web_quality import inspect_image,near_duplicate
from cs_web_photos import allowed_brand,valid_decision,discover_brands,approved_rows
class WebPhotoTests(unittest.TestCase):
    def test_quality(self):
        y,x=np.indices((600,900))
        a=(((x//16+y//16)%2)*180+35).astype(np.uint8)
        im=Image.fromarray(a)
        self.assertTrue(inspect_image(im)[0])
        self.assertFalse(inspect_image(im.filter(ImageFilter.GaussianBlur(8)))[0])
        self.assertFalse(inspect_image(im.resize((300,200)))[0])
        self.assertTrue(near_duplicate('0000000000000000','0000000000000003'))
    def test_discovery(self):
        with patch('cs_web_photos.subcats',return_value=['BMW automobiles','Opel automobiles','Automobiles by model by brand']):
            self.assertEqual(discover_brands(),['BMW','Opel'])
        self.assertFalse(allowed_brand('Honda',{'honda'}))
        self.assertTrue(allowed_brand('Opel',{'honda'}))
    def test_hash_bound_approval(self):
        row={'sha256':'a'}
        self.assertFalse(valid_decision(row,{'decision':'APPROVED','sha256':'b'}))
        self.assertTrue(valid_decision(row,{'decision':'APPROVED','sha256':'a'}))
    def test_no_automatic_approval(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch('cs_web_photos.records',return_value=iter([{'id':'commons-1','sha256':'a'}])),patch('cs_web_photos.decisions',return_value={}):
                self.assertEqual(approved_rows(root,[]),[])
