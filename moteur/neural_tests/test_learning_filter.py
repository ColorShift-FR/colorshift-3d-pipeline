import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_cleanup_detector import classify
from cs_web_quality import inspect_image
from cs_random_references import migrate_filter
from cs_reference_download import metadata
from PIL import Image
import numpy as np
class LearningFilterTests(unittest.TestCase):
    def test_loose_training_only(self):
        cats=['background','car','truck','person']
        boxes=[[40,200,380,420],[700,100,780,150]]
        self.assertFalse(classify(boxes,[1,1],[.72,.60],cats,1000,800)[0])
        self.assertTrue(classify(boxes,[1,1],[.72,.60],cats,1000,800,training=True)[0])
        self.assertFalse(classify([],[],[],cats,1000,800,training=True)[0])
        self.assertFalse(classify([[0,100,500,500]],[1],[.99],cats,1000,800,training=True)[0])
        self.assertFalse(classify([[100,100,500,500],[550,100,950,500]],[1,1],[.90,.85],cats,1000,800,training=True)[0])
    def test_smaller_training_image(self):
        y,x=np.indices((320,560))
        im=Image.fromarray((((x//12+y//12)%2)*150+50).astype(np.uint8))
        self.assertTrue(inspect_image(im,training=True)[0])
        self.assertFalse(inspect_image(im)[0])
        self.assertFalse(inspect_image(Image.new('RGB',(800,600),'white'),training=True)[0])
    def test_reconsider_automatic_rejects_once(self):
        state={'attempted':['a','b'],'records':[{'catalog_photo_id':'a'}],'rejected':1}
        self.assertTrue(migrate_filter(state))
        self.assertEqual(state['attempted'],['a'])
        self.assertEqual(len(state['records']),1)
        self.assertFalse(migrate_filter(state))
    def test_rights_gate_still_active(self):
        page={'title':'File:Example.jpg','pageid':7,'imageinfo':[{'width':800,'height':500,'mime':'image/jpeg','size':100,'url':'https://upload.wikimedia.org/a.jpg','descriptionurl':'https://commons.wikimedia.org/wiki/File:Example.jpg','extmetadata':{'LicenseUrl':{'value':'https://creativecommons.org/licenses/by/4.0/'},'Artist':{'value':'Example'},'Restrictions':{'value':'permission required'}}}]}
        group={'make':'Example','model':'Car','category':'example/car','split':'train'}
        self.assertIsNone(metadata(page,group,training=True))
