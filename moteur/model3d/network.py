"""ColorShift geometry network: 20 ordered views to voxel logits."""
from torch import nn
import torch
import torch.nn.functional as F
from shared.encoder import Encoder
from shared.expert import ExpertTokens
class MeshV3(nn.Module):
    def __init__(self,view_count=20,expert=False):
        super().__init__()
        self.view_count=view_count
        self.encoder=Encoder(4)
        self.expert=ExpertTokens(256,layers=4,tokens=view_count) if expert else None
        self.fine=nn.Sequential(nn.Linear(32+3+18+1,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,1)) if expert else None
        self.teacher_depth=nn.Linear(256,256) if expert else None
        self.teacher_features=nn.Linear(256,384) if expert else None
        if self.fine is not None:
            nn.init.zeros_(self.fine[-1].weight);nn.init.zeros_(self.fine[-1].bias)
        self.fuse=nn.Sequential(nn.Linear(view_count*256,768),nn.SiLU(),nn.Linear(768,32*4**3),nn.SiLU())
        self.decoder=nn.Sequential(nn.ConvTranspose3d(32,24,4,2,1),nn.GroupNorm(8,24),nn.SiLU(),
            nn.ConvTranspose3d(24,16,4,2,1),nn.GroupNorm(8,16),nn.SiLU(),
            nn.ConvTranspose3d(16,8,4,2,1),nn.SiLU(),nn.Conv3d(8,1,3,padding=1))
    def encode_volume(self,views):
        b,n,c,h,w=views.shape
        if n!=self.view_count or c!=4:raise ValueError('Ordered RGBA views required')
        x=F.interpolate(views.reshape(b*n,c,h,w),size=(64,64),mode='bilinear',align_corners=False)
        tokens=self.encoder(x).reshape(b,n,256)
        if self.expert is not None:tokens=tokens+self.expert(tokens)
        return self.fuse(tokens.reshape(b,-1)).reshape(b,32,4,4,4)
    def forward(self,views):
        return self.decoder(self.encode_volume(views))[:,0]
    def query(self,latent,coarse,points):
        # XYZ occupancy is stored in tensor depth/height/width order; grid_sample
        # accepts W,H,D so reverse the coordinate order for both grids.
        grid=points.flip(-1)[:,None,None,:,:]
        f=F.grid_sample(latent,grid,align_corners=True,padding_mode='border')[:,:,0,0].transpose(1,2)
        z=F.grid_sample(coarse[:,None],grid,align_corners=True,padding_mode='border')[:,:,0,0].transpose(1,2)
        angles=points[...,None]*points.new_tensor([3.14159265,6.2831853,12.5663706])
        code=torch.cat((angles.sin().flatten(-2),angles.cos().flatten(-2)),dim=-1)
        return (z+self.fine(torch.cat((f,points,code,z),-1)))[...,0]
    def fine_forward(self,views,points):
        latent=self.encode_volume(views);coarse=self.decoder(latent)[:,0]
        return self.query(latent,coarse,points)
    @torch.no_grad()
    def fine_grid(self,views,resolution=128,chunk=32768):
        if self.fine is None or resolution not in (64,128):raise ValueError('Fine geometry unavailable')
        latent=self.encode_volume(views);coarse=self.decoder(latent)[:,0]
        axis=torch.linspace(-1,1,resolution,device=views.device)
        xyz=torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape(-1,3)
        return torch.cat([self.query(latent,coarse,p[None].expand(len(views),-1,-1)) for p in xyz.split(chunk)],1).reshape(len(views),resolution,resolution,resolution)
    def teacher_loss(self,image,features,depth,mask):
        x=F.interpolate(image,size=(64,64),mode='bilinear',align_corners=False)
        code=self.encoder(x)
        m=F.interpolate(mask,size=(16,16),mode='area')
        pooled=(features*m).sum((-1,-2))/m.sum((-1,-2)).clamp_min(1)
        semantic=(1-F.cosine_similarity(self.teacher_features(code),pooled,dim=-1)).mean()
        d=F.interpolate(depth,size=(16,16),mode='bilinear',align_corners=False)
        relative=((self.teacher_depth(code).reshape(-1,1,16,16).sigmoid()-d).abs()*m).sum()/m.sum().clamp_min(1)
        return semantic+.5*relative
    def load_compatible(self,weights):
        missing,unexpected=self.load_state_dict(weights,strict=False)
        allowed={k for k in self.state_dict() if k.startswith(('expert.','fine.','teacher_depth.','teacher_features.'))}
        new={k for k in allowed if not k.startswith('expert.')}
        if unexpected or set(missing) not in (set(),allowed,new):raise ValueError('Incompatible mesh checkpoint')
        return bool(missing)
