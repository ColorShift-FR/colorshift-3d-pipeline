import sys,unittest,tempfile,json
from unittest.mock import patch
from PIL import Image
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_reference_download import license_id,metadata,child_allowed,find_library,verified_catalog_rows,register,sha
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

    def test_library_selection(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);root=base/'ColorShift-References';child=root/'photos'/'BMW';child.mkdir(parents=True)
            (root/'references.json').write_text('{}')
            self.assertEqual(find_library(root),root.resolve())
            self.assertEqual(find_library(child),root.resolve())
            self.assertEqual(find_library(base),root.resolve())
            self.assertEqual(find_library(root/'references.json'),root.resolve())
            unrelated=base/'empty';unrelated.mkdir()
            self.assertIsNone(find_library(unrelated))
    def test_register_incomplete_without_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'references.json').write_text(json.dumps({'schema':1,'origin':'COMMONS_PHOTO_REFERENCES','photos':[]}))
            config=root/'config.json';config.write_text('existing')
            with patch('cs_reference_download.CONFIG',config),patch('builtins.input',side_effect=AssertionError('Must not ask before validation')):
                self.assertEqual(register(root),2)
            self.assertEqual(config.read_text(),'existing')
    def test_verify_files_and_activation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=[]
            for n,split in enumerate(('train','validation')):
                p=root/f'{n}.png';Image.new('RGB',(16,16),(n,0,0)).save(p)
                rows.append(dict(id=f'commons-{n}',name=f'Car {n}',group=f'Group {n}',split=split,file=p.name,sha256=sha(p),author='A',license='CC-BY-4.0',license_url='https://creativecommons.org/licenses/by/4.0/',source_page='https://commons.wikimedia.org/wiki/File:Car.jpg',camera='UNKNOWN',identity_status='CATEGORY_LABEL_UNVERIFIED'))
            (root/'references.json').write_text(json.dumps({'schema':1,'origin':'COMMONS_PHOTO_REFERENCES','photos':rows}))
            self.assertEqual(len(verified_catalog_rows(root)[0]),2)
            config=root/'config.json'
            with patch('cs_reference_download.CONFIG',config),patch('builtins.input',return_value='OUI'):
                self.assertEqual(register(root),0)
            self.assertEqual(len(json.loads(config.read_text())['approved_files']),2)
            (root/'1.png').unlink()
            self.assertEqual(verified_catalog_rows(root)[1]['missing_file'],1)
            with patch('cs_reference_download.CONFIG',config),patch('builtins.input',side_effect=AssertionError('Must not ask')):
                self.assertEqual(register(root),2)
            self.assertEqual(len(json.loads(config.read_text())['approved_files']),2)
