import os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
ENGINE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ENGINE))
sys.path.insert(0,str(ENGINE/'scripts'))
from mobile.programs import Programs,ProgramError,read_dict,write_dict
import cs_v5_train

class MobileProgramTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.repo=Path(self.temp.name);self.local=self.repo/'local'
        self.p=Programs(self.repo,self.local)
        self.token='a'*32
    def lock(self,mode='train',token=None):
        write_dict(self.p.lock,{'pid':1234,'mode':mode,'run_id':token or self.token})
    def test_command_allowlist(self):
        self.assertEqual(self.p.command('update')[-2:],['-Action','update'])
        self.assertEqual(self.p.command('train')[-2:],['-Action','train'])
        self.assertTrue(self.p.command('train')[-3].endswith('windows.ps1'))
        self.assertTrue(self.p.command('update')[-3].endswith('bootstrap.ps1'))
        for action in ('shell','cmd.exe','../../foo','start; del'):
            with self.assertRaises(ValueError):self.p.command(action)
            with self.assertRaises(ValueError):self.p.submit(action)
    def test_update_refuses_active_worker(self):
        self.lock()
        with patch.object(self.p,'spawn') as spawn:
            self.p.run('update')
            spawn.assert_not_called()
        self.assertEqual(self.p.status()['phase'],'error')
    def test_stop_matches_worker_and_does_not_remove_worker_lock(self):
        self.lock()
        def finish(_):
            flag=read_dict(self.p.stop_file)
            self.assertEqual(flag['pid'],1234);self.assertEqual(flag['run_id'],self.token)
            self.assertTrue(self.p.lock.is_file())
            with patch.object(cs_v5_train,'ROOT',self.repo),patch.dict(os.environ,{'CS_WORKER_RUN_ID':self.token,'CS_WORKER_PID':'1234'}):
                self.assertTrue(cs_v5_train.mobile_stop_requested())
            with patch.object(cs_v5_train,'ROOT',self.repo),patch.dict(os.environ,{'CS_WORKER_RUN_ID':'b'*32,'CS_WORKER_PID':'1234'}):
                self.assertFalse(cs_v5_train.mobile_stop_requested())
            self.p.lock.unlink()
        with patch('mobile.programs.time.sleep',side_effect=finish):
            self.p.stop()
        self.assertFalse(self.p.stop_file.exists())
    def test_other_worker_not_stopped(self):
        self.lock('generation')
        with self.assertRaises(ProgramError):self.p.stop()
        self.assertTrue(self.p.lock.is_file());self.assertFalse(self.p.stop_file.exists())
    def test_no_update_or_start_after_stop_failure(self):
        with patch.object(self.p,'stop',side_effect=ProgramError('Arrêt non confirmé')),patch.object(self.p,'update') as update,patch.object(self.p,'start') as start:
            self.p.run('update_restart')
            update.assert_not_called();start.assert_not_called()
        self.assertEqual(self.p.status()['phase'],'error')
    def test_update_failure_does_not_start(self):
        with patch.object(self.p,'stop'),patch.object(self.p,'wait_child_exit'),patch.object(self.p,'spawn',return_value=Mock(wait=Mock(return_value=1))),patch.object(self.p,'start') as start:
            self.p.run('update_restart')
            start.assert_not_called()
        self.assertEqual(self.p.status()['phase'],'error')
    def test_successful_sequence_and_saved_result(self):
        calls=[]
        self.p.reload_server=lambda:calls.append('reload')
        with patch.object(self.p,'stop',side_effect=lambda:calls.append('stop')),patch.object(self.p,'wait_child_exit',side_effect=lambda:calls.append('idle')),patch.object(self.p,'update',side_effect=lambda:calls.append('update')),patch.object(self.p,'start',side_effect=lambda:calls.append('start')):
            self.p.run('update_restart')
        self.assertEqual(calls,['stop','idle','update','start','reload'])
        self.assertEqual(Programs(self.repo,self.local).status()['phase'],'done')
    def test_start_confirms_own_worker(self):
        def spawn(_):
            self.lock(token=self.p.launch_id)
            return Mock(poll=Mock(return_value=None))
        with patch.object(self.p,'spawn',side_effect=spawn):
            self.p.start()
        self.assertEqual(self.p.worker()['run_id'],self.p.launch_id)
        self.assertFalse(read_dict(self.p.pause_file)['pause_requested'])
    def test_other_worker_not_reported_as_success(self):
        def spawn(_):
            self.lock(token='b'*32)
            return Mock(poll=Mock(return_value=None))
        with patch.object(self.p,'spawn',side_effect=spawn):
            with self.assertRaises(ProgramError):self.p.start()
