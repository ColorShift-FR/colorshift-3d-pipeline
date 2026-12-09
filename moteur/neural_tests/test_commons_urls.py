import sys,unittest
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_reference_download import metadata,normalized_url,trusted_url,SafeRedirect
class CommonsURLTests(unittest.TestCase):
    def page(self,**changes):
        info={'url':'https://upload.wikimedia.org/wikipedia/commons/a/a0/Car.jpg','descriptionurl':'https://commons.wikimedia.org/wiki/File:Car.jpg','mime':'image/jpeg','width':1200,'height':800,'size':2000,'extmetadata':{'LicenseUrl':{'value':'https://creativecommons.org/licenses/by/4.0/'},'Artist':{'value':'Example author'}}}
        info.update(changes)
        return {'title':'File:Car.jpg','pageid':7,'imageinfo':[info]}
    def read(self,**changes):
        return metadata(self.page(**changes),{'make':'Example','model':'Car','category':'example/car','split':'train'})
    def test_normalize_official_urls(self):
        r=self.read(descriptionurl='http://commons.wikimedia.org/wiki/File:Car.jpg',thumburl='//upload.wikimedia.org/wikipedia/commons/thumb/Car.jpg')
        self.assertEqual(r['download_url'],'https://upload.wikimedia.org/wikipedia/commons/thumb/Car.jpg')
        self.assertTrue(r['source_page'].startswith('https://'))
    def test_missing_page_and_thumbnail_fallback(self):
        r=self.read(descriptionurl='',thumburl='https://unexpected.example/car.jpg')
        self.assertEqual(r['source_page'],'https://commons.wikimedia.org/?curid=7')
        self.assertEqual(r['download_url'],r['source_url'])
        self.assertIsNone(self.read(thumburl='https://unexpected.example/car.jpg',size=999999999))
    def test_unsafe_origins_never_downloaded(self):
        for url in ('https://upload.wikimedia.org.evil.example/car.jpg','//evil.example/car.jpg','https://upload.wikimedia.org@evil.example/a','https://upload.wikimedia.org:8443/a','file:///car.jpg'):
            self.assertIsNone(normalized_url(url,'upload.wikimedia.org'))
        self.assertIsNone(self.read(url='https://evil.example/a',thumburl=''))
    def test_detailed_reason(self):
        stats=Counter()
        r=metadata(self.page(url='',thumburl='https://evil.example/a'),{'make':'Example','model':'Car','category':'example/car','split':'train'},stats)
        self.assertIsNone(r)
        self.assertEqual(stats['untrusted_download_url_thumb_unexpected_origin_original_missing'],1)
