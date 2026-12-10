"""Internal spatial representation for novel-view synthesis.
Volume layout is (z,y,x); calibrated corpus occupancy is (x,y,z).
No external mesh, template or pretrained generator is used.
"""
import torch
from torch import nn
import torch.nn.functional as F

class SpatialVolume(nn.Module):
    def __init__(self):
        super().__init__()
        self.identity=nn.Sequential(nn.AdaptiveAvgPool2d(4),nn.Flatten(),nn.Linear(1024,256),nn.SiLU())
        self.seed=nn.Linear(256,48*4**3)
        self.volume=nn.Sequential(nn.ConvTranspose3d(48,32,4,2,1),nn.GroupNorm(8,32),nn.SiLU(),
                                  nn.ConvTranspose3d(32,24,4,2,1),nn.GroupNorm(8,24),nn.SiLU(),
                                  nn.Conv3d(24,17,3,padding=1))
        self.detail=nn.Sequential(nn.Conv3d(17,32,3,padding=1),nn.GroupNorm(8,32),nn.SiLU(),nn.Conv3d(32,32,3,padding=1),nn.SiLU(),nn.Conv3d(32,17,3,padding=1))
        nn.init.zeros_(self.detail[-1].weight);nn.init.zeros_(self.detail[-1].bias)
        self.features=nn.Conv2d(17,64,3,padding=1)
        # Start sparse, leaving room for learned occupancy rather than a solid box.
        with torch.no_grad():self.volume[-1].bias[16]=-2.
    def forward(self,maps):
        b,n=maps.shape[:2]
        identity=self.identity(maps.flatten(0,1)).reshape(b,n,256).mean(1)
        coarse=self.volume(self.seed(identity).reshape(b,48,4,4,4))
        fine=F.interpolate(coarse,scale_factor=2,mode='trilinear',align_corners=True)
        return fine+self.detail(fine)
    def project(self,volume,poses,size=32):
        b,n=poses.shape[:2];p=poses.reshape(-1,4)
        sa,ca,se,ce=p.unbind(-1)
        normal=torch.stack((ca*ce,sa*ce,se),-1)
        right=torch.stack((-sa,ca,torch.zeros_like(sa)),-1)
        up=torch.stack((-ca*se,-sa*se,ce),-1)
        u=torch.linspace(-1.12,1.12,size,device=p.device,dtype=p.dtype)
        depth=48 if volume.shape[-1]>=32 else 32
        d=torch.linspace(1.6,-1.6,depth,device=p.device,dtype=p.dtype)
        zz,yy,xx=torch.meshgrid(d,u.flip(0),u,indexing='ij')
        grid=normal[:,None,None,None,:]*zz[None,...,None]+right[:,None,None,None,:]*xx[None,...,None]+up[:,None,None,None,:]*yy[None,...,None]
        # Padding must be transparent, not sigmoid(0).
        src=torch.cat((volume[:,:16],volume[:,16:].sigmoid()),1)
        src=src[:,None].expand(b,n,-1,-1,-1,-1).reshape(b*n,17,*volume.shape[-3:])
        sample=F.grid_sample(src,grid,mode='bilinear',padding_mode='zeros',align_corners=True)
        a=1-(1-sample[:,16:17].clamp(0,1)*.7).pow(32/depth)
        trans=torch.cumprod(torch.cat((torch.ones_like(a[:,:,:1]),1-a+1e-6),2),2)[:,:,:-1]
        w=a*trans
        coverage=w.sum(2).clamp(0,1)
        features=(sample[:,:16]*w).sum(2)
        return self.features(torch.cat((features,coverage),1)),coverage.reshape(b,n,1,size,size)
    def occupancy_loss(self,maps,occupancy,volume=None):
        logits=(self(maps) if volume is None else volume)[:,16:17]
        target=F.interpolate(occupancy[:,None].permute(0,1,4,3,2).float(),size=logits.shape[-3:],mode='area')
        prob=logits.sigmoid()
        return F.binary_cross_entropy_with_logits(logits,target)+1-(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
