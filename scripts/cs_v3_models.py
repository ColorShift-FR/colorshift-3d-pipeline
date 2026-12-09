"""Own reference-conditioned Photo V3 and twenty-view geometry network."""
import torch
from torch import nn
import torch.nn.functional as F
from cs_models import VIEWS,camera_features,ConditionalBlock,mesh_loss
VERSION=3
SIZE=128
VIEWS20=tuple(v for v in VIEWS if v not in {(120,45),(240,45),(300,45),(0,90)})
INDICES=[VIEWS.index(v) for v in VIEWS20]
assert len(VIEWS20)==20
def cameras(device):
    return torch.stack([camera_features(*v) for v in VIEWS20]).to(device)
class Encoder(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(channels,32,5,2,2),nn.GroupNorm(8,32),nn.SiLU(),
            nn.Conv2d(32,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),
            nn.Conv2d(64,96,3,2,1),nn.GroupNorm(8,96),nn.SiLU(),
            nn.Conv2d(96,128,3,2,1),nn.GroupNorm(8,128),nn.SiLU(),
            nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(2048,256),nn.SiLU())
    def forward(self,x):return self.net(x)
class PhotoV3(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Encoder(3)
        self.fuse=nn.Sequential(nn.Linear(512,256),nn.SiLU(),nn.Linear(256,256))
        self.cond=nn.Sequential(nn.Linear(260,128),nn.SiLU(),nn.Linear(128,128))
        self.seed=nn.Linear(256,96*8*8)
        self.blocks=nn.ModuleList([ConditionalBlock(96,96),ConditionalBlock(96,64),ConditionalBlock(64,32),ConditionalBlock(32,24)])
        self.out=nn.Conv2d(24,4,3,padding=1)
    def encode(self,refs):
        if refs.ndim!=5 or refs.shape[1] not in (1,2) or refs.shape[2]!=3:raise ValueError('One or two RGB references required')
        b,n,c,h,w=refs.shape
        z=self.encoder(refs.reshape(b*n,c,h,w)).reshape(b,n,256)
        return self.fuse(torch.cat([z.mean(1),z.max(1).values],1))
    def decode(self,z,poses):
        if poses.ndim!=3 or poses.shape[0]!=len(z) or poses.shape[-1]!=4:raise ValueError('Camera layout')
        b,n,_=poses.shape
        z=z[:,None].expand(-1,n,-1).reshape(b*n,256)
        c=self.cond(torch.cat([z,poses.reshape(b*n,4)],1))
        x=self.seed(z).reshape(b*n,96,8,8)
        for block in self.blocks:x=block(F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False),c)
        raw=self.out(x).sigmoid()
        return (torch.cat([raw[:,:3]*raw[:,3:4],raw[:,3:4]],1)*2-1).reshape(b,n,4,SIZE,SIZE)
    def forward(self,refs,poses):return self.decode(self.encode(refs),poses)
class MeshV3(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Encoder(4)
        self.fuse=nn.Sequential(nn.Linear(20*256,768),nn.SiLU(),nn.Linear(768,32*4**3),nn.SiLU())
        self.decoder=nn.Sequential(nn.ConvTranspose3d(32,24,4,2,1),nn.GroupNorm(8,24),nn.SiLU(),
            nn.ConvTranspose3d(24,16,4,2,1),nn.GroupNorm(8,16),nn.SiLU(),
            nn.ConvTranspose3d(16,8,4,2,1),nn.SiLU(),nn.Conv3d(8,1,3,padding=1))
    def forward(self,views):
        b,n,c,h,w=views.shape
        if n!=20 or c!=4:raise ValueError('Twenty ordered RGBA views required')
        x=F.interpolate(views.reshape(b*n,c,h,w),size=(64,64),mode='bilinear',align_corners=False)
        return self.decoder(self.fuse(self.encoder(x).reshape(b,-1)).reshape(b,32,4,4,4))[:,0]
def photo_loss(pred,target):
    a=(pred[:,:,3]+1)/2;t=(target[:,:,3]+1)/2
    dice=1-(2*(a*t).sum()+1)/(a.sum()+t.sum()+1)
    return F.l1_loss(pred,target)+dice+F.l1_loss(F.avg_pool2d(pred.flatten(0,1),4),F.avg_pool2d(target.flatten(0,1),4))
@torch.no_grad()
def all_views(model,refs,chunk=2):
    z=model.encode(refs);poses=cameras(refs.device)[None].expand(len(refs),-1,-1)
    return torch.cat([model.decode(z,poses[:,i:i+chunk]) for i in range(0,20,chunk)],1)
