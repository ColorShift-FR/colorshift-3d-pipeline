"""ColorShift geometry network: 20 ordered views to voxel logits."""
from torch import nn
import torch.nn.functional as F
from shared.encoder import Encoder
class MeshV3(nn.Module):
    def __init__(self,view_count=20):
        super().__init__()
        self.view_count=view_count
        self.encoder=Encoder(4)
        self.fuse=nn.Sequential(nn.Linear(view_count*256,768),nn.SiLU(),nn.Linear(768,32*4**3),nn.SiLU())
        self.decoder=nn.Sequential(nn.ConvTranspose3d(32,24,4,2,1),nn.GroupNorm(8,24),nn.SiLU(),
            nn.ConvTranspose3d(24,16,4,2,1),nn.GroupNorm(8,16),nn.SiLU(),
            nn.ConvTranspose3d(16,8,4,2,1),nn.SiLU(),nn.Conv3d(8,1,3,padding=1))
    def forward(self,views):
        b,n,c,h,w=views.shape
        if n!=self.view_count or c!=4:raise ValueError('Ordered RGBA views required')
        x=F.interpolate(views.reshape(b*n,c,h,w),size=(64,64),mode='bilinear',align_corners=False)
        return self.decoder(self.fuse(self.encoder(x).reshape(b,-1)).reshape(b,32,4,4,4))[:,0]
