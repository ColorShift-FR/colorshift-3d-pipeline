import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from PIL import Image
from cs_3drealcar_cleanup import plan_scan,plan,apply,MIN_KEEP
class CleanupTests(unittest.TestCase):
    def test_permanent_scoped_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'0-200';root.mkdir();scan=root/'2024_07_09_14_16_50';scan.mkdir()
            (scan/'export_refined.obj').write_bytes(b'mesh')
            (scan/'world_map.arkit').write_bytes(b'map')
            (scan/'textured_output.jpg').write_bytes(b'texture')
            image=Image.fromarray(np.tile(np.arange(128,dtype=np.uint8),(128,1)))
            for n in range(100):
                image.save(scan/f'frame_{n:05d}.jpg')
                (scan/f'frame_{n:05d}.json').write_text('{}')
            other=root/'unrelated';other.mkdir();(other/'frame_00001.jpg').write_bytes(b'other')
            data=plan(root)
            self.assertGreater(data['planned'],0)
            self.assertLessEqual(data['planned'],100-MIN_KEEP)
            with patch('cs_3drealcar_cleanup.OUT',Path(d)/'report'):
                result=apply(root,data)
            self.assertEqual(result['photos_deleted'],data['planned'])
            self.assertEqual(result['cameras_deleted'],result['photos_deleted'])
            self.assertGreaterEqual(len(list(scan.glob('frame_*.jpg'))),MIN_KEEP)
            for name in ('export_refined.obj','world_map.arkit','textured_output.jpg'):
                self.assertTrue((scan/name).exists())
            self.assertTrue((other/'frame_00001.jpg').exists())
    def test_distinct_frames_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            rng=np.random.default_rng(42)
            for n in range(60):
                Image.fromarray(rng.integers(0,256,(100,100,3),dtype=np.uint8)).save(folder/f'frame_{n:05d}.png')
            self.assertEqual(plan_scan(folder),(60,[]))
    def test_small_scan_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            for n in range(5):Image.new('RGB',(64,64)).save(folder/f'frame_{n:05d}.jpg')
            self.assertEqual(plan_scan(folder),(5,[]))
