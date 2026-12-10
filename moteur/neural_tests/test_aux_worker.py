import sys,unittest
from pathlib import Path
from unittest.mock import Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_aux_worker import AuxWorker

class AuxWorkerTests(unittest.TestCase):
    def test_dead_process_retried_after_cooldown(self):
        failed=Mock();first=Mock(pid=10);second=Mock(pid=11)
        first.poll.return_value=None;second.poll.return_value=None
        worker=AuxWorker(Path('teacher.py'),'Teacher',lambda:{},failed)
        with patch('cs_aux_worker.subprocess.Popen',side_effect=[first,second]) as popen,patch('cs_aux_worker.time.monotonic',return_value=100) as clock:
            self.assertTrue(worker.ensure())
            self.assertTrue(worker.ensure())
            self.assertEqual(popen.call_count,1)
            first.poll.return_value=7
            self.assertFalse(worker.ensure());failed.assert_called_once_with(7)
            clock.return_value=399;self.assertFalse(worker.ensure())
            clock.return_value=401;self.assertTrue(worker.ensure())
            self.assertEqual(popen.call_count,2)
            self.assertEqual(popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'],'')
            worker.__exit__(None,None,None)
            second.stdin.close.assert_called_once()
    def test_finished_pilot_never_relaunched(self):
        with patch('cs_aux_worker.subprocess.Popen') as popen:
            worker=AuxWorker(Path('pilot.py'),'Pilot',lambda:{},Mock(),complete=lambda:True)
            self.assertFalse(worker.ensure());popen.assert_not_called()
    def test_disabled_teacher_never_launched(self):
        with patch('cs_aux_worker.subprocess.Popen') as popen:
            worker=AuxWorker(Path('teacher.py'),'Teacher',lambda:{},Mock(),enabled=False)
            self.assertFalse(worker.ensure());popen.assert_not_called()
