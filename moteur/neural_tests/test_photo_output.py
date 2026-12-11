import sys,tempfile,unittest
from pathlib import Path
import torch
from PIL import Image
ENGINE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ENGINE))
from photo.output_image import BACKGROUND,tensor_image,flatten_image,save_photo_pair

class PhotoOutputTests(unittest.TestCase):
    def sample(self):
        # Premultiplied red: invisible, opaque, and half transparent.
        x=torch.tensor([[[0.,1.,.5]],[[0.,0.,0.]],[[0.,0.,0.]],[[0.,1.,.5]]])
        return x*2-1
    def test_composite_without_mutation(self):
        t=self.sample();before=t.clone()
        im=tensor_image(t,BACKGROUND)
        self.assertEqual(im.mode,'RGB')
        self.assertEqual(im.getpixel((0,0)),BACKGROUND)
        self.assertEqual(im.getpixel((1,0)),(255,0,0))
        self.assertEqual(im.getpixel((2,0)),(228,100,100))
        self.assertTrue(torch.equal(before,t))
        raw=tensor_image(t)
        self.assertEqual(raw.mode,'RGBA')
        self.assertEqual(raw.getpixel((2,0)),(255,0,0,128))
    def test_pair_keeps_native_dimensions_and_alpha(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'00.png'
            t=self.sample().repeat(1,512,512)
            save_photo_pair(p,t)
            with Image.open(p) as im:
                self.assertEqual(im.mode,'RGB');self.assertEqual(im.size,(1536,512))
            with Image.open(p.parent/'rgba'/p.name) as im:
                self.assertEqual(im.mode,'RGBA');self.assertEqual(im.size,(1536,512))
                self.assertEqual(im.getpixel((0,0))[3],0)
    def test_existing_render_and_rgb(self):
        im=Image.new('RGBA',(7,9),(100,150,200,0))
        flat=flatten_image(im)
        self.assertEqual(flat.size,(7,9));self.assertEqual(flat.getpixel((0,0)),BACKGROUND)
        rgb=tensor_image(torch.zeros(3,2,2),BACKGROUND)
        self.assertEqual(rgb.mode,'RGB');self.assertEqual(rgb.getpixel((0,0)),(128,128,128))
