import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_reference_download import license_id,metadata,child_allowed
class ReferenceLicenseTests(unittest.TestCase):
    def test_allowed(self):
        self.assertEqual(license_id('https://creativecommons.org/licenses/by/4.0/'),'CC-BY-4.0')
        self.assertIsNone(license_id('https://creativecommons.org/licenses/by-nc/4.0/'))
        self.assertEqual(license_id('https://creativecommons.org/licenses/by-sa/4.0/'),'CC-BY-SA-4.0')
        self.assertEqual(license_id('https://creativecommons.org/licenses/by/2.0/deed.en'),'CC-BY-2.0')
        self.assertIsNone(license_id('https://creativecommons.org/licenses/by-nd/4.0/'))
        self.assertIsNone(license_id('https://example.com/licenses/by/4.0/'))
    def test_metadata_never_asserts_camera_or_identity(self):
        group={'make':'Example','model':'Test','category':'Example Test','split':'train'}
        page={'title':'File:Example car.jpg','pageid':7,'imageinfo':[{'url':'https://upload.wikimedia.org/a.jpg','descriptionurl':'https://commons.wikimedia.org/wiki/File:Example.jpg','mime':'image/jpeg','width':1200,'height':800,'size':1000,'extmetadata':{'LicenseUrl':{'value':'https://creativecommons.org/licenses/by/4.0/'},'Artist':{'value':'Example author'}}}]}
        r=metadata(page,group);self.assertEqual(r['camera'],'UNKNOWN');self.assertEqual(r['identity_status'],'CATEGORY_LABEL_UNVERIFIED')
        page['imageinfo'][0]['extmetadata']['LicenseUrl']['value']='https://creativecommons.org/licenses/by-nc/4.0/'
        self.assertIsNone(metadata(page,group))

    def test_child_scope(self):
        self.assertTrue(child_allowed('Honda Civic (2015)','Honda Civic (2015) sedan'))
        self.assertFalse(child_allowed('Honda Civic (2015)','Honda Civic (2000) sedan'))
        self.assertFalse(child_allowed('Honda Civic (2015)','Honda Civic (2015) sedan details'))
    def test_sharealike_is_flagged(self):
        group={'make':'Example','model':'Test','category':'Example Test','split':'train'}
        page={'title':'File:Example car.jpg','pageid':7,'imageinfo':[{'url':'https://upload.wikimedia.org/a.jpg','descriptionurl':'https://commons.wikimedia.org/wiki/File:Example.jpg','mime':'image/jpeg','width':1200,'height':800,'size':1000,'extmetadata':{'LicenseUrl':{'value':'https://creativecommons.org/licenses/by-sa/4.0/'},'Artist':{'value':'Example author'}}}]}
        self.assertEqual(metadata(page,group)['rights_status'],'SHAREALIKE_REVIEW_REQUIRED')
