import sys,tempfile,unittest,time
from pathlib import Path
from unittest.mock import patch,Mock
ENGINE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ENGINE/'scripts'))
from cs_parallel_collection import Collector,retry_delay,acquire_writer_lock

class ParallelCollectionTests(unittest.TestCase):
    def test_cpu_worker_and_orderly_shutdown(self):
        proc=Mock();proc.poll.return_value=None
        with patch('cs_parallel_collection.subprocess.Popen',return_value=proc) as popen:
            with Collector(8) as collector:
                self.assertTrue(collector.ensure())
                self.assertEqual(popen.call_count,1)
                env=popen.call_args.kwargs['env']
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'')
                self.assertIn(int(env['OMP_NUM_THREADS']),range(1,5))
                proc.stdin.close.assert_not_called()
            proc.stdin.close.assert_called_once()
            proc.wait.assert_called_once()
    def test_failed_spawn_keeps_training_available(self):
        with patch('cs_parallel_collection.subprocess.Popen',side_effect=OSError) as popen:
            with Collector(8) as collector:
                self.assertFalse(collector.ensure())
                self.assertEqual(popen.call_count,1)
    def test_provider_backoff_independent(self):
        self.assertEqual(retry_delay('OFFLINE',{}),600)
        self.assertEqual(retry_delay('CACHE_FULL',{}),1800)
        self.assertEqual(retry_delay('COLLECTING',{}),2)
        with patch('cs_parallel_collection.time.time',return_value=100):
            self.assertGreaterEqual(retry_delay('RATE_LIMITED',{'retry_after':1800}),1700)
    def test_exclusive_writer(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'collector.lock';a=acquire_writer_lock(p)
            self.assertIsNotNone(a)
            try:self.assertIsNone(acquire_writer_lock(p))
            finally:a.close()
            b=acquire_writer_lock(p);self.assertIsNotNone(b);b.close()
