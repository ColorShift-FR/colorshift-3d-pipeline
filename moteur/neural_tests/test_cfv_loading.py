import sys,threading,unittest
from pathlib import Path
from unittest.mock import Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_cfv_orientation import load_backbone,BACKBONE,BACKBONE_REV
from cs_cfv_auto import CFVWorker

class MissingCache(Exception):pass

class CFVLoadingTests(unittest.TestCase):
    def test_cached_files_never_trigger_download(self):
        download=Mock(side_effect=lambda *a,**kw:str(Path('snapshot')/kw['filename']))
        model=Mock()
        modules={'huggingface_hub':Mock(hf_hub_download=download),'huggingface_hub.errors':Mock(LocalEntryNotFoundError=MissingCache),'transformers':Mock(AutoModel=model)}
        with patch.dict(sys.modules,modules):
            load_backbone(Mock(),threading.Event())
        self.assertEqual(download.call_count,2)
        for call in download.call_args_list:
            self.assertTrue(call.kwargs['local_files_only'])
            self.assertEqual(call.args[0],BACKBONE)
            self.assertEqual(call.kwargs['revision'],BACKBONE_REV)
        self.assertTrue(model.from_pretrained.call_args.kwargs['local_files_only'])
        self.assertEqual(model.from_pretrained.call_args.args[0],'snapshot')
    def test_only_missing_file_downloaded(self):
        download=Mock(side_effect=['snapshot/config.json',MissingCache(),'snapshot/model.safetensors'])
        model=Mock();publish=Mock()
        modules={'huggingface_hub':Mock(hf_hub_download=download),'huggingface_hub.errors':Mock(LocalEntryNotFoundError=MissingCache),'transformers':Mock(AutoModel=model)}
        with patch.dict(sys.modules,modules):
            load_backbone(publish,threading.Event())
        self.assertEqual(download.call_count,3)
        self.assertEqual(download.call_args.kwargs['filename'],'model.safetensors')
        self.assertNotIn('local_files_only',download.call_args.kwargs)
        publish.assert_any_call('DOWNLOAD_BACKBONE',current_file='DINOv2 : model.safetensors')
    def test_timeout_targets_only_cfv_child(self):
        worker=CFVWorker();worker.enabled=True
        child=Mock(pid=77);child.poll.return_value=None;worker.proc=child
        status={'pid':77,'phase':'LOADING','updated':100}
        with patch('cs_cfv_auto.read_status',return_value=status),patch('cs_cfv_auto.time.monotonic',return_value=10) as clock,patch('cs_reference_download.save') as save:
            worker.started=worker.last_notice=10
            self.assertTrue(worker.ensure())
            clock.return_value=311
            self.assertFalse(worker.ensure())
            child.terminate.assert_called_once()
            self.assertIsNone(worker.proc)
            self.assertEqual(save.call_args.args[1]['error'],'CFV_PROGRESS_TIMEOUT')
            self.assertEqual(worker.next_launch,611)
