import io,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from PIL import Image,features
from cs_carimages import photo_extension
from cs_cleanup_detector import classify
class PhotoFormatTests(unittest.TestCase):
    def test_static_png_and_jpeg(self):
        for fmt,ext in [('JPEG','.jpg'),('PNG','.png')]:
            data=io.BytesIO();Image.new('RGB',(480,320)).save(data,format=fmt);data.seek(0)
            with Image.open(data) as im:self.assertEqual(photo_extension(im,True),ext)
    @unittest.skipUnless(features.check('webp'),'Pillow WebP unavailable')
    def test_webp(self):
        data=io.BytesIO();Image.new('RGB',(480,320)).save(data,format='WEBP');data.seek(0)
        with Image.open(data) as im:
            self.assertEqual(photo_extension(im,True),'.webp')
            self.assertIsNone(photo_extension(im,False))
    def test_animation_rejected(self):
        data=io.BytesIO();Image.new('RGB',(40,40),'red').save(data,format='GIF',save_all=True,append_images=[Image.new('RGB',(40,40),'blue')]);data.seek(0)
        with Image.open(data) as im:self.assertIsNone(photo_extension(im,True))
    def test_overlapping_aliases_not_two_cars(self):
        cats=['background','car','truck']
        boxes=[[100,180,850,620],[115,190,840,610]]
        self.assertTrue(classify(boxes,[1,2],[.95,.70],cats,1000,800,training=True)[0])
        self.assertFalse(classify(boxes,[1,2],[.95,.70],cats,1000,800)[0])
    def test_actual_second_car_rejected(self):
        self.assertFalse(classify([[100,100,450,500],[550,100,900,500]],[1,1],[.96,.91],['background','car'],1000,800,training=True)[0])
