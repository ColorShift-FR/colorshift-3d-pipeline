import sys,unittest,random,threading
from pathlib import Path
from unittest.mock import patch
ENGINE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ENGINE/'scripts'),str(ENGINE)]
import torch
from torch import nn
import torch.nn.functional as F
from cs_turbo import Prefetch,AdaptiveBatch,order_real_blocks,loader_settings
from cs_v5_train import backward_real_batch

class TurboTests(unittest.TestCase):
    def test_prefetch_order_and_parallel_loading(self):
        barrier=threading.Barrier(2)
        def load(i):
            if i<2:barrier.wait(timeout=5)
            return i*10
        with Prefetch(range(6),load,workers=2,depth=3) as p:
            self.assertEqual(len(p.queue),3)
            self.assertEqual(p.take(2),[0,10])
            self.assertLessEqual(len(p.queue),3)
            self.assertEqual(p.take(3),[20,30,40])
            self.assertEqual(p.take(),[50])
    def test_oom_reduces_batch_without_losing_examples(self):
        m=nn.Linear(1,1);opt=torch.optim.AdamW(m.parameters(),lr=.01)
        t=AdaptiveBatch('cuda',max_batch=4,start=4)
        seen=[]
        def backward(items):
            if len(items)>2:raise torch.cuda.OutOfMemoryError('test')
            m(torch.tensor(items,dtype=torch.float32)[:,None]).square().mean().backward()
            seen.extend(items);return items
        with patch('torch.cuda.mem_get_info',return_value=(5*1024**3,8*1024**3)),patch('torch.cuda.memory_reserved',return_value=0),patch('torch.cuda.memory_allocated',return_value=0),patch('torch.cuda.reset_peak_memory_stats'),patch('torch.cuda.max_memory_allocated',return_value=1024**3),patch('torch.cuda.empty_cache'):
            self.assertEqual(t.run([1,2,3,4],opt,backward,m.parameters()),[1,2,3,4])
        self.assertEqual(seen,[1,2,3,4])
        self.assertEqual(t.updates,2)
        self.assertEqual(t.oom_retries,1)
        self.assertEqual(t.max_used,2)
        self.assertEqual(t.examples,4)
        self.assertEqual(float(opt.state[m.weight]['step']),2.)
    def test_low_ram_limits_queue(self):
        with patch('cs_turbo.available_ram',return_value=512*1024**2):
            self.assertEqual(loader_settings(),(1,1))
    def test_reorder_preserves_exercises(self):
        rows=[{'title':'','weak_mask_quality':{'target_resolution':s}} for s in (512,256,512,256,1024)]
        ex=[([r],r,False) for r in rows]
        result=order_real_blocks(ex,8)
        self.assertCountEqual([id(e) for e in result[:4]],[id(e) for e in ex[:4]])
        self.assertCountEqual([id(e) for e in result[4:]],[id(ex[i%5]) for i in range(4,8)])
    def test_photo_batch_matches_mean_of_separate_gradients(self):
        torch.set_num_threads(2)
        class Student(nn.Module):
            def __init__(self):
                super().__init__();self.conv=nn.Conv2d(3,4,1);self.native_head=None;self.teacher_heads=None;self.calls=[]
            def reconstruct_observed(self,x,resolution=256):
                self.calls.append(len(x))
                raw=self.conv(F.interpolate(x,size=(resolution,resolution),mode='area')).sigmoid()
                return torch.cat([raw[:,:3]*raw[:,3:4],raw[:,3:4]],1)*2-1
        torch.manual_seed(8);m=Student();single=Student();single.load_state_dict(m.state_dict())
        items=[]
        for seed in (12,19):
            row=dict(title='',split='train',weak_mask_quality={'target_resolution':256})
            t=torch.rand(4,64,64)*2-1;t[3]=1
            ex=([row],row,False);prepared=(torch.zeros(1,1,3,64,64),torch.zeros(1,1,6),t,False)
            items.append((ex,prepared,seed))
        reports=backward_real_batch(m,items,'cpu')
        self.assertEqual(m.calls,[2])
        for item in items:backward_real_batch(single,[item],'cpu')
        self.assertEqual(single.calls,[1,1])
        self.assertEqual(len(reports),2)
        for a,b in zip(m.parameters(),single.parameters()):
            self.assertTrue(torch.allclose(a.grad,b.grad/2,atol=2e-6,rtol=2e-4))
