"""ColorShift geometry network: 20 ordered views to voxel logits."""
from torch import nn
import torch.nn.functional as F
from shared.encoder import Encoder
from shared.expert import ExpertTokens
class MeshV3(nn.Module):
    def __init__(self,view_count=20,expert=False):
        super().__init__()
        self.view_count=view_count
        self.encoder=Encoder(4)
        self.expert=ExpertTokens(256,layers=4,tokens=view_count) if expert else None
        self.fuse=nn.Sequential(nn.Linear(view_count*256,768),nn.SiLU(),nn.Linear(768,32*4**3),nn.SiLU())
        self.decoder=nn.Sequential(nn.ConvTranspose3d(32,24,4,2,1),nn.GroupNorm(8,24),nn.SiLU(),
            nn.ConvTranspose3d(24,16,4,2,1),nn.GroupNorm(8,16),nn.SiLU(),
            nn.ConvTranspose3d(16,8,4,2,1),nn.SiLU(),nn.Conv3d(8,1,3,padding=1))
    def forward(self,views):
        b,n,c,h,w=views.shape
        if n!=self.view_count or c!=4:raise ValueError('Ordered RGBA views required')
        x=F.interpolate(views.reshape(b*n,c,h,w),size=(64,64),mode='bilinear',align_corners=False)
        tokens=self.encoder(x).reshape(b,n,256)
        if self.expert is not None:tokens=tokens+self.expert(tokens)
        return self.decoder(self.fuse(tokens.reshape(b,-1)).reshape(b,32,4,4,4))[:,0]
    def load_compatible(self,weights):
        missing,unexpected=self.load_state_dict(weights,strict=False)
        allowed={k for k in self.state_dict() if k.startswith('expert.')}
        if unexpected or set(missing) not in (set(),allowed):raise ValueError('Incompatible mesh checkpoint')
        return bool(missing)
