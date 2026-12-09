import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from PIL import Image
from cs_3drealcar_cleanup import analyse,select_candidates,approved_plan,apply,MAX_KEEP,automatic_plan,MIN_AUTO_KEEP
class CleanupTests(unittest.TestCase):
    def fixture(self,d,n=26):
        root=Path(d)/'0-200';root.mkdir();folder=root/'2024_07_09_14_16_50';folder.mkdir()
        (folder/'export_refined.obj').write_bytes(b'mesh')
        (folder/'world_map.arkit').write_bytes(b'map')
        (folder/'textured_output.jpg').write_bytes(b'texture')
        rng=np.random.default_rng(42)
        y,x=np.indices((500,800));base=((x//12+y//12)%2)*150+50
        for i in range(n):
            im=np.stack([base,np.roll(base,i*3,axis=1),np.roll(base,i*5,axis=0)],axis=-1).astype(np.uint8)
            Image.fromarray(im).save(folder/f'frame_{i:05d}.jpg')
            (folder/f'frame_{i:05d}.json').write_text('{}')
        return root,folder
    def test_reviewed_max20_permanent(self):
        with tempfile.TemporaryDirectory() as d:
            root,folder=self.fixture(d)
            other=root/'unrelated';other.mkdir();(other/'frame_00001.jpg').write_bytes(b'other')
            rows=analyse(folder);chosen=select_candidates(rows)
            self.assertTrue(1<=len(chosen)<=MAX_KEEP)
            data=approved_plan(root,folder,rows,chosen)
            with patch('cs_3drealcar_cleanup.OUT',Path(d)/'report'):
                result=apply(root,data)
            self.assertEqual(result['errors'],0)
            self.assertEqual(result['photos_deleted'],26-len(chosen))
            self.assertEqual(result['cameras_deleted'],result['photos_deleted'])
            self.assertEqual({p.name for p in folder.glob('frame_*.jpg')},set(chosen))
            for n in ('export_refined.obj','world_map.arkit','textured_output.jpg'):self.assertTrue((folder/n).is_file())
            self.assertTrue((other/'frame_00001.jpg').is_file())
    def test_empty_selection_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root,folder=self.fixture(d,2);rows=analyse(folder)
            with self.assertRaises(ValueError):approved_plan(root,folder,rows,[])
    def test_changed_selection_blocks_all_deletion(self):
        with tempfile.TemporaryDirectory() as d:
            root,folder=self.fixture(d,3);rows=analyse(folder)
            chosen=select_candidates(rows,limit=1);self.assertEqual(len(chosen),1)
            data=approved_plan(root,folder,rows,chosen)
            (folder/chosen[0]).write_bytes(b'changed')
            with self.assertRaises(ValueError):apply(root,data)
            self.assertEqual(len(list(folder.glob('frame_*.jpg'))),3)
    def test_no_review_no_deletion(self):
        with tempfile.TemporaryDirectory() as d:
            root,folder=self.fixture(d,2)
            with self.assertRaises(ValueError):apply(root,{'schema':2,'reviewed':False})
            self.assertEqual(len(list(folder.glob('frame_*.jpg'))),2)
    def test_bad_image_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            root,folder=self.fixture(d,1)
            Image.new('RGB',(800,500),(5,5,5)).save(folder/'frame_00001.jpg')
            rows=analyse(folder)
            self.assertNotIn('frame_00001.jpg',select_candidates(rows))
            with self.assertRaises(ValueError):approved_plan(root,folder,rows,['frame_00001.jpg'])

class FakeDetector:
    def __init__(self,reject=()):self.reject=set(reject)
    def inspect(self,paths):
        return [(p.name not in self.reject,'dominant_vehicle' if p.name not in self.reject else 'possible_crop',.95) for p in paths]

class AutomaticCleanupTests(CleanupTests):
    def test_automatic_selection_and_delete(self):
        with tempfile.TemporaryDirectory() as d:
            root,folder=self.fixture(d,26)
            rows=analyse(folder)
            # Replace only synthetic feature fingerprints to ensure distinct fixture views.
            for i,r in enumerate(rows):
                r['features']['dh']=(1<<i) if i<64 else i
                r['features']['thumb']=np.full((64,64,3),i*9,dtype=np.int16)
            bad={'frame_00000.jpg','frame_00001.jpg'}
            detector=FakeDetector(bad)
            data,report=automatic_plan(root,folder,rows,detector)
            self.assertIsNotNone(data)
            self.assertEqual(len(data['keep']),20)
            self.assertTrue(bad.isdisjoint({r['name'] for r in data['keep']}))
            with patch('cs_3drealcar_cleanup.OUT',Path(d)/'report'):
                result=apply(root,data,detector)
            self.assertEqual(result['photos_deleted'],6)
            self.assertEqual(len(list(folder.glob('frame_*.jpg'))),20)
            self.assertTrue((folder/'export_refined.obj').exists())
    def test_insufficient_detection_no_delete(self):
        with tempfile.TemporaryDirectory() as d:
            root,folder=self.fixture(d,3)
            data,report=automatic_plan(root,folder,analyse(folder),FakeDetector())
            self.assertIsNone(data)
            self.assertEqual(report['status'],'SKIPPED_TOO_FEW_CONFIDENT_VIEWS')
            self.assertEqual(len(list(folder.glob('frame_*.jpg'))),3)
    def test_detector_failure_does_not_authorize(self):
        with tempfile.TemporaryDirectory() as d:
            root,folder=self.fixture(d,3)
            with self.assertRaises(RuntimeError):
                with patch.object(FakeDetector,'inspect',side_effect=RuntimeError('offline')):
                    automatic_plan(root,folder,analyse(folder),FakeDetector())
            self.assertEqual(len(list(folder.glob('frame_*.jpg'))),3)
