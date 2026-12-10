import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from cs_optim_state import pack_optim,restore_optim
from train_colorshift import atomic_torch

def make(n=3):
    m=torch.nn.Linear(n,2)
    return m,torch.optim.AdamW(m.parameters(),lr=1e-3)

def step(m,o):
    o.zero_grad(set_to_none=True)
    m(torch.ones(1,3)).square().mean().backward();o.step()

class OptimState(unittest.TestCase):
    def test_roundtrip_exact_continuation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'working.pt';m,o=make();step(m,o);step(m,o)
            atomic_torch(p,{'dataset':'ds','cycle':42,'weights':m.state_dict(),'optimizer':pack_optim(m,o)})
            c=torch.load(p,map_location='cpu',weights_only=True)
            same,opt=make();same.load_state_dict(c['weights'])
            self.assertTrue(restore_optim(same,opt,c['optimizer']))
            self.assertEqual(len(opt.state),2)
            step(m,o);step(same,opt)
            for a,b in zip(m.parameters(),same.parameters()):self.assertTrue(torch.equal(a,b))
            self.assertEqual(c['cycle'],42)
    def test_legacy_and_incompatible_state(self):
        m,o=make();step(m,o);payload=pack_optim(m,o)
        same,opt=make(4)
        self.assertFalse(restore_optim(same,opt,payload))
        self.assertEqual(len(opt.state),0)
        same,opt=make()
        self.assertFalse(restore_optim(same,opt,None))
        self.assertEqual(len(opt.state),0)
        payload['state']['state'][0]['exp_avg']=torch.zeros(3)
        self.assertFalse(restore_optim(same,opt,payload))
        self.assertEqual(len(opt.state),0)
    def test_nonfinite_moments_rejected_and_fresh_lr_preserved(self):
        m,o=make();step(m,o);payload=pack_optim(m,o)
        same,opt=make();opt.param_groups[0]['lr']=5e-4
        self.assertTrue(restore_optim(same,opt,payload))
        self.assertEqual(opt.param_groups[0]['lr'],5e-4)
        payload['state']['state'][0]['exp_avg'][0,0]=float('nan')
        same,opt=make()
        self.assertFalse(restore_optim(same,opt,payload))
        self.assertFalse(opt.state)
if __name__=='__main__':unittest.main()
