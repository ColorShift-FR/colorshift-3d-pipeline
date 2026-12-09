import sys,unittest
from pathlib import Path
from unittest.mock import patch,Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_training_awake import TrainingAwake
from cs_training_dashboard import sanitize,render
class ContinuousTests(unittest.TestCase):
    def test_release_system_request(self):
        a=TrainingAwake();a.active=True;a.api=Mock()
        a.release();a.api.assert_called_once_with(0x80000000)
        self.assertFalse(a.active)
    def test_non_windows(self):
        with patch('cs_training_awake.os.name','posix'):
            self.assertFalse(TrainingAwake().acquire())
    def test_disk_low_status(self):
        self.assertEqual(sanitize({'status':'DISK_LOW'})['status'],'DISK_LOW')
        self.assertIn('espace disque insuffisant',render({'status':'DISK_LOW'},'2026-12-09 00:00:00','a'*40))
