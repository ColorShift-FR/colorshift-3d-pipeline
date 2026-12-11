import sys,unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_dino_cpu import DinoCPU

class DinoCPUParityTests(unittest.TestCase):
    def test_transformers_parity(self):
        from transformers import Dinov2Config,Dinov2Model
        torch.manual_seed(771)
        c=Dinov2Config(hidden_size=48,num_attention_heads=4,num_hidden_layers=2,
                       image_size=518,patch_size=14,mlp_ratio=4,
                       hidden_act='gelu',layer_norm_eps=1e-6,
                       qkv_bias=True,use_swiglu_ffn=False)
        c._attn_implementation='sdpa'
        model=Dinov2Model(c).eval()
        direct=DinoCPU(c.to_dict(),model.state_dict())
        x=torch.randn(2,3,224,224)
        with torch.inference_mode():
            expected=model(pixel_values=x).last_hidden_state
            actual=direct(pixel_values=x).last_hidden_state
        self.assertEqual(tuple(actual.shape),(2,257,48))
        torch.testing.assert_close(actual,expected,rtol=2e-4,atol=2e-5)
        broken=dict(model.state_dict());broken.pop('layernorm.weight')
        with self.assertRaises(ValueError):DinoCPU(c.to_dict(),broken)
