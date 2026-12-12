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
        # Keep the original coarse attention and its learned positional weights.
        # Add a bounded fine-query residual using the same trained projections.
        b,v,c,h,w=layout.shape;r=references.shape[1]
        q=F.adaptive_avg_pool2d(layout.flatten(0,1),(16,16)).flatten(2).transpose(1,2).reshape(b,v,256,c)
        ref=F.adaptive_avg_pool2d(references.flatten(0,1),(16,16)).flatten(2).transpose(1,2).reshape(b,r,256,c)
        def attend(q,ref,pos):
            n=q.shape[2];m=ref.shape[2]
            query=self.query(q+pos).reshape(b*v,n,4,16).transpose(1,2)
            key=self.key(ref+pos).reshape(b,r*m,4,16).transpose(1,2)
            value=self.value(ref).reshape(b,r*m,4,16).transpose(1,2)
            key=key[:,None].expand(-1,v,-1,-1,-1).reshape(b*v,4,r*m,16)
            value=value[:,None].expand(-1,v,-1,-1,-1).reshape(b*v,4,r*m,16)
            # Bound query chunks; CUDA SDPA can use fused attention kernels.
            result=torch.cat([F.scaled_dot_product_attention(part,key,value)
                              for part in query.split(256,dim=2)],dim=2)
            return self.output(result.transpose(1,2).reshape(b*v,n,c))
        coarse=attend(q,ref,self.position).transpose(1,2).reshape(b*v,c,16,16)
        base=F.interpolate(coarse,size=(h,w),mode='bilinear',align_corners=False)
        if (h,w)!=(32,32):
            return base.reshape(b,v,c,h,w)
        pos=F.interpolate(self.position.reshape(1,16,16,c).permute(0,3,1,2),
                          size=(32,32),mode='bilinear',align_corners=False)
        pos=pos.flatten(2).transpose(1,2).unsqueeze(1)
        fine_q=layout.flatten(3).transpose(2,3)
        fine_ref=references.flatten(3).transpose(2,3)
        fine=attend(fine_q,fine_ref,pos).transpose(1,2).reshape(b*v,c,h,w)
        # Preserve coarse identity and geometry while recovering spatial detail.
        low=F.interpolate(F.avg_pool2d(fine,2),size=(h,w),mode='bilinear',align_corners=False)
        return (base+.25*(fine-low)).reshape(b,v,c,h,w)
