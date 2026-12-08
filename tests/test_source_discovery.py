import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from source_discovery import candidates,license_id
class SourceDiscoveryTests(unittest.TestCase):
    def test_strict_filter_and_no_auto_approval(self):
        item={'uid':'a'*32,'name':'Vehicle candidate','user':{'username':'author'},'isDownloadable':True,'license':{'url':'https://creativecommons.org/licenses/by/4.0/'}}
        blocked={**item,'uid':'b'*32,'license':{'url':'https://creativecommons.org/licenses/by-nc/4.0/'}}
        out=candidates({'results':[item,blocked,{**item,'isDownloadable':False},{**item,'license':None}]})
        self.assertEqual(len(out),1);self.assertFalse(out[0]['identity_verified']);self.assertFalse(out[0]['rights_verified'])
    def test_license_host_and_kind(self):
        self.assertIsNone(license_id('https://example.com/licenses/by/4.0/'))
        self.assertIsNone(license_id('https://creativecommons.org/licenses/by-sa/4.0/'))
        self.assertEqual(license_id('https://creativecommons.org/publicdomain/zero/1.0/'),'CC0-1.0')
