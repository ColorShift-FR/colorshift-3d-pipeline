import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_prepare_diagnostics import error_signature,known_geometry_failure,collect,tail
class DiagnosticTests(unittest.TestCase):
    def test_signature(self):
        text='Traceback (most recent call last):\n  File "foo.py", line 7\nValueError: No reliable horizontal longitudinal axis\nBlender quit\n'
        s=error_signature(text)
        self.assertTrue(known_geometry_failure(s))
        self.assertFalse(known_geometry_failure('TypeError: unexpected enum'))
    def test_last_stage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);sample=root/'real-example';sample.mkdir()
            (sample/'volume.log').write_text('ok')
            (sample/'render.log').write_text('RuntimeError: device unavailable')
            self.assertEqual(collect(root),[sample/'render.log'])
            self.assertIn('device unavailable',tail(sample/'render.log'))
