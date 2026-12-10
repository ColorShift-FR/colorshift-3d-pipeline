import sys,unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_training_dashboard import sanitize,render,update
class DashboardTests(unittest.TestCase):
    def test_only_aggregate_fields(self):
        d={'status':'RUNNING','phase':'TRAINING','cycle':2,'batch':5,'batches':10,'scores':{'photo':30.25,'mesh_reference':float('nan'),'PRIVATE_SENTINEL_97':'private'},'path':'C:/Users/PRIVATE_SENTINEL_97','token':'PRIVATE_SENTINEL_97','names':['PRIVATE_SENTINEL_97'],'stage':'PRIVATE_SENTINEL_97'}
        clean=sanitize(d);self.assertEqual(clean['scores'],{'photo':30.25})
        body=render(d,'2026-12-09 00:00:00','a'*40)
        self.assertIn('50.0 %',body);self.assertNotIn('PRIVATE_SENTINEL_97',body);self.assertNotIn('nan',body)
    def test_rate_limit_and_offline(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'dashboard.json'
            with patch('cs_training_dashboard.FILE',p),patch('cs_training_dashboard.revision',return_value='a'*40),patch('cs_training_dashboard.send',return_value=False) as send:
                update(enabled=True,reset=True,force=True,status='RUNNING',cycle=1)
                update(enabled=True,batch=2,batches=5)
                self.assertEqual(send.call_count,1)
                self.assertEqual(json.loads(p.read_text())['data']['batch'],2)
                update(enabled=True,force=True,status='STOPPED')
                self.assertEqual(send.call_count,2)
                self.assertEqual(json.loads(p.read_text())['data']['status'],'STOPPED')
    def test_disabled_no_file(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'dashboard.json'
            with patch('cs_training_dashboard.FILE',p):update(enabled=False,force=True,status='RUNNING')
            self.assertFalse(p.exists())
    def test_local_countdown_without_network(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'dashboard.json'
            with patch('cs_training_dashboard.FILE',p),patch('cs_training_dashboard.revision',return_value='a'*40),patch('cs_training_dashboard.send') as send:
                update(enabled=True,reset=True,sync=False,phase='BETWEEN_CYCLES',wait_seconds=30,collection_retry_seconds=600,collection_status='OFFLINE')
                send.assert_not_called()
                data=json.loads(p.read_text())['data']
                self.assertEqual(data['wait_seconds'],30)
                self.assertEqual(data['collection_retry_seconds'],600)
                self.assertEqual(data['phase'],'BETWEEN_CYCLES')
                def check_local_first(_):
                    self.assertEqual(json.loads(p.read_text())['data']['phase'],'TRAINING')
                    return True
                send.side_effect=check_local_first
                update(enabled=True,force=True,phase='TRAINING',batch=1,batches=48)
                send.assert_called_once()
