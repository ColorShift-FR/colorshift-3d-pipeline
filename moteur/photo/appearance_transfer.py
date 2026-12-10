"""Learned reference feature retrieval, not pixel copying or camera estimation."""
import torch
from torch import nn
import torch.nn.functional as F

class AppearanceTransfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Linear(64,64)
        self.key=nn.Linear(64,64)
        self.value=nn.Linear(64,64)
        self.output=nn.Linear(64,64)
        self.position=nn.Parameter(torch.zeros(1,1,256,64))
        nn.init.normal_(self.position,std=.01)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,layout,references):
        # layout B,V,C,32,32; references B,R,C,32,32.
        # 256 queries and at most 5*256 reference tokens per view.
        b,v,c,h,w=layout.shape;r=references.shape[1]
        q=F.adaptive_avg_pool2d(layout.flatten(0,1),(16,16)).flatten(2).transpose(1,2).reshape(b,v,256,c)
        ref=F.adaptive_avg_pool2d(references.flatten(0,1),(16,16)).flatten(2).transpose(1,2).reshape(b,r,256,c)
        query=self.query(q+self.position).reshape(b*v,256,4,16).transpose(1,2)
        key=self.key(ref+self.position).reshape(b,r*256,4,16).transpose(1,2)
        value=self.value(ref).reshape(b,r*256,4,16).transpose(1,2)
        key=key[:,None].expand(-1,v,-1,-1,-1).reshape(b*v,4,r*256,16)
        value=value[:,None].expand(-1,v,-1,-1,-1).reshape(b*v,4,r*256,16)
        result=F.scaled_dot_product_attention(query,key,value).transpose(1,2).reshape(b*v,256,c)
        residual=self.output(result).transpose(1,2).reshape(b*v,c,16,16)
        return F.interpolate(residual,size=(h,w),mode='bilinear',align_corners=False).reshape(b,v,c,h,w)
