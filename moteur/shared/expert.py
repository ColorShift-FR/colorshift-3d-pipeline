"""ColorShift student attention blocks, initialized locally (no teacher weights)."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

class ExpertTokens(nn.Module):
    def __init__(self,input_dim,width=768,layers=8,tokens=64):
        super().__init__()
        self.in_proj=nn.Linear(input_dim,width)
        self.position=nn.Parameter(torch.zeros(1,tokens,width))
        nn.init.normal_(self.position,std=.02)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(width,12,width*4,dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(layers)])
        self.norm=nn.LayerNorm(width)
        self.out_proj=nn.Linear(width,input_dim)
        nn.init.zeros_(self.out_proj.weight);nn.init.zeros_(self.out_proj.bias)
    def forward(self,tokens):
        # Mixed precision only in the new attention branch. Keep geometry and
        # pixel losses at their established precision.
        use_bf16=tokens.is_cuda and self.training and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=tokens.device.type,dtype=torch.bfloat16,enabled=use_bf16):
            x=self.in_proj(tokens)+self.position[:,:tokens.shape[1]]
            for layer in self.blocks:
                if self.training and torch.is_grad_enabled():x=checkpoint(layer,x,use_reentrant=False)
                else:x=layer(x)
            out=self.out_proj(self.norm(x))
        return out.to(tokens.dtype)

class PhotoExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens=ExpertTokens(64,layers=8,tokens=64)
    def forward(self,maps):
        # 64 tokens per reference, not 262,144 pixel tokens.
        x=F.adaptive_avg_pool2d(maps,(8,8)).flatten(2).transpose(1,2)
        y=self.tokens(x).transpose(1,2).reshape(len(maps),64,8,8)
        return maps+F.interpolate(y,size=maps.shape[-2:],mode='bilinear',align_corners=False)
