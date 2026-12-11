import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_dependency_stamp import BASELINE,CURRENT,RUNTIME,stamp_for,eligible,reconcile

class DependencyStampTests(unittest.TestCase):
    def test_only_known_migration(self):
        old=stamp_for(BASELINE,RUNTIME)
        self.assertTrue(eligible(old,CURRENT,RUNTIME))
        self.assertTrue(eligible(stamp_for(BASELINE.replace(b'\n',b'\r\n'),RUNTIME),CURRENT,RUNTIME))
        self.assertFalse(eligible('unknown',CURRENT,RUNTIME))
        self.assertFalse(eligible(old,CURRENT+b'new-package\n',RUNTIME))
        self.assertFalse(eligible(old,CURRENT,b'windows-runtime-3\n'))
    def test_update_only_after_success(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'scripts').mkdir()
            (root/'requirements.txt').write_bytes(CURRENT)
            (root/'scripts'/'dependencies-version.txt').write_bytes(RUNTIME)
            stamp=root/'stamp';old=stamp_for(BASELINE,RUNTIME);stamp.write_text(old)
            with self.assertRaises(ValueError):reconcile(root,stamp,Mock(side_effect=ValueError('missing')))
            self.assertEqual(stamp.read_text(),old)
            check=Mock()
            self.assertTrue(reconcile(root,stamp,check));check.assert_called_once_with(CURRENT)
            self.assertEqual(stamp.read_text(),stamp_for(CURRENT,RUNTIME))
            self.assertFalse(reconcile(root,stamp,check))
