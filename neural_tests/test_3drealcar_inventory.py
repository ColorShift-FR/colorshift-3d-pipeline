import sys,unittest,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_3drealcar_inventory import inventory
class InventoryTests(unittest.TestCase):
    def test_inventory_pairs_and_mesh_priority(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);scan=root/'nested'/'20240101';scan.mkdir(parents=True)
            for name in ('frame_1.jpg','frame_2.jpg','export.obj','export_refined.obj'):(scan/name).write_bytes(b'test')
            (scan/'frame_1.json').write_text(json.dumps({'camera':[]}))
            (root/'archive.zip').write_bytes(b'test')
            r=inventory(root)
            self.assertEqual(r['stats']['scans'],1)
            self.assertEqual(r['stats']['photos'],2)
            self.assertEqual(r['stats']['paired_camera_files'],1)
            self.assertEqual(r['stats']['archives'],1)
            self.assertTrue(r['scans'][0]['candidate_mesh'].endswith('export_refined.obj'))
            self.assertEqual(r['scans'][0]['geometry_status'],'REVIEW_REQUIRED')
            self.assertEqual(r['scans'][0]['camera_keys'],['camera'])
    def test_empty(self):
        with tempfile.TemporaryDirectory() as d:self.assertEqual(inventory(Path(d))['stats']['scans'],0)
