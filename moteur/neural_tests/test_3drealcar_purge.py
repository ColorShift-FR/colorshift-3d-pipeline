import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_3drealcar_cleanup import purge_rejected,analyse
from PIL import Image
class PurgeTests(unittest.TestCase):
    def fixture(self,d):
        root=Path(d)/'0-200';root.mkdir();folder=root/'2024_07_09_14_16_50';folder.mkdir()
        (folder/'export_refined.obj').write_bytes(b'mesh')
        Image.new('RGB',(800,500)).save(folder/'frame_00001.jpg')
        (folder/'frame_00001.json').write_text('{}')
        other=root/'unrelated';other.mkdir();(other/'keep.txt').write_text('keep')
        return root,folder,analyse(folder)
    def test_purge_rejected_scan_only(self):
        with tempfile.TemporaryDirectory() as d:
            root,folder,rows=self.fixture(d)
            with patch('cs_3drealcar_cleanup.OUT',Path(d)/'report'):
                result=purge_rejected(root,folder,rows,{'status':'SKIPPED_TOO_FEW_CONFIDENT_VIEWS','photos':1,'selected':0})
            self.assertEqual(result['status'],'REJECTED_SCAN_DELETED')
            self.assertFalse(folder.exists())
            self.assertTrue((root/'unrelated'/'keep.txt').exists())
    def test_error_or_changed_scan_protected(self):
        with tempfile.TemporaryDirectory() as d:
            root,folder,rows=self.fixture(d)
            with self.assertRaises(ValueError):purge_rejected(root,folder,rows,{'status':'SKIPPED_ERROR'})
            (folder/'frame_00001.jpg').write_bytes(b'changed')
            with self.assertRaises(ValueError):purge_rejected(root,folder,rows,{'status':'SKIPPED_TOO_FEW_CONFIDENT_VIEWS','photos':1,'selected':0})
            self.assertTrue(folder.exists())
