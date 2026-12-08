"""ColorShift neural architectures. Random initialization only; no pretrained components."""
import math
import torch
from torch import nn
import torch.nn.functional as F

VERSION=1
IMAGE_SIZE=128
GRID_SIZE=32
TEXT_SIZE=96
VIEWS=[(az,el) for el in [0,20,45] for az in range(0,360,60)]
VIEWS += [(90,0),(270,0),(45,20),(135,20),(225,20),(315,20),(0,90)]
VIEWS.remove((60,45))
RECON_VIEWS=[VIEWS.index(v) for v in [(0,0),(90,0),(180,0),(270,0)]]
STEPS=200

def text_tokens(name):
    raw=name.strip().casefold().encode('utf-8')[:TEXT_SIZE]
    return torch.tensor([b+1 for b in raw]+[0]*(TEXT_SIZE-len(raw)),dtype=torch.long)
def camera_features(az,el):
    a,e=math.radians(az),math.radians(el)
    return torch.tensor([math.sin(a),math.cos(a),math.sin(e),math.cos(e)],dtype=torch.float32)

class ConditionalBlock(nn.Module):
    def __init__(self,a,b,c=128):
        super().__init__()
        self.conv=nn.Conv2d(a,b,3,padding=1)
        self.norm=nn.GroupNorm(8,b)
        self.cond=nn.Linear(c,b*2)
        self.out=nn.Conv2d(b,b,3,padding=1)
        self.skip=nn.Conv2d(a,b,1) if a!=b else nn.Identity()
    def forward(self,x,c):
        y=self.norm(self.conv(x));scale,bias=self.cond(c).chunk(2,dim=1)
        y=y*(1+scale[:,:,None,None])+bias[:,:,None,None]
        return self.out(F.silu(y))+self.skip(x)

class CSPhoto(nn.Module):
    """Own small camera-conditioned diffusion denoiser; RGBA output."""
    def __init__(self):
        super().__init__()
        self.tokens=nn.Embedding(257,16,padding_idx=0)
        self.text=nn.Sequential(nn.Flatten(),nn.Linear(TEXT_SIZE*16,128),nn.SiLU())
        self.condition=nn.Sequential(nn.Linear(128+4+4,128),nn.SiLU(),nn.Linear(128,128))
        self.a=ConditionalBlock(4,32);self.b=ConditionalBlock(32,64);self.c=ConditionalBlock(64,96)
        self.mid=ConditionalBlock(96,96)
        self.up1=ConditionalBlock(160,64);self.up2=ConditionalBlock(96,32)
        self.out=nn.Conv2d(32,4,3,padding=1)
    def forward(self,x,t,tokens,camera):
        t=t.float()/STEPS
        tt=torch.stack([t,torch.sin(t*math.pi),torch.cos(t*math.pi),torch.sin(t*2*math.pi)],dim=1)
        cond=self.condition(torch.cat([self.text(self.tokens(tokens)),camera,tt],dim=1))
        a=self.a(x,cond);b=self.b(F.avg_pool2d(a,2),cond);c=self.c(F.avg_pool2d(b,2),cond)
        z=self.mid(c,cond)
        z=self.up1(torch.cat([F.interpolate(z,size=b.shape[-2:],mode='nearest'),b],dim=1),cond)
        z=self.up2(torch.cat([F.interpolate(z,size=a.shape[-2:],mode='nearest'),a],dim=1),cond)
        return self.out(z)

def schedule(device):
    beta=torch.linspace(.0005,.04,STEPS,device=device)
    alpha=1-beta
    return beta,alpha,alpha.cumprod(0)
def photo_loss(model,x,tokens,cameras):
    t=torch.randint(STEPS,(x.shape[0],),device=x.device)
    _,_,abar=schedule(x.device)
    a=abar[t,None,None,None];eps=torch.randn_like(x)
    return F.mse_loss(model(a.sqrt()*x+(1-a).sqrt()*eps,t,tokens,cameras),eps)

@torch.inference_mode()
def sample_photo(model,tokens,camera,seed,steps=40):
    """Deterministic DDIM sampling from noise; not retrieval or image lookup."""
    device=tokens.device;g=torch.Generator(device=device).manual_seed(seed)
    x=torch.randn((len(tokens),4,IMAGE_SIZE,IMAGE_SIZE),device=device,generator=g)
    _,_,abar=schedule(device)
    times=torch.linspace(STEPS-1,0,steps,device=device).round().long().unique_consecutive()
    for i,t in enumerate(times):
        eps=model(x,t.expand(len(tokens)),tokens,camera)
        a=abar[t];x0=((x-(1-a).sqrt()*eps)/a.sqrt()).clamp(-1,1)
        if i+1==len(times):x=x0
        else:
            prev=abar[times[i+1]];x=prev.sqrt()*x0+(1-prev).sqrt()*eps
    return (x+1)/2

class CSReconstruction(nn.Module):
    """Own multi-view convolutional encoder and volumetric occupancy decoder."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(4,24,5,stride=2,padding=2),nn.SiLU(),
            nn.Conv2d(24,48,3,stride=2,padding=1),nn.SiLU(),nn.Conv2d(48,64,3,stride=2,padding=1),nn.SiLU(),
            nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(64*16,128),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(4*128,512),nn.SiLU(),nn.Linear(512,32*4**3),nn.SiLU())
        self.decoder=nn.Sequential(nn.ConvTranspose3d(32,24,4,2,1),nn.GroupNorm(8,24),nn.SiLU(),
            nn.ConvTranspose3d(24,16,4,2,1),nn.GroupNorm(8,16),nn.SiLU(),
            nn.ConvTranspose3d(16,8,4,2,1),nn.SiLU(),nn.Conv3d(8,1,3,padding=1))
    def forward(self,views):
        b,n,c,h,w=views.shape
        if n!=4 or c!=4:raise ValueError('Four ordered RGBA views required')
        z=self.encoder(views.reshape(b*n,c,h,w)).reshape(b,n*128)
        return self.decoder(self.fuse(z).reshape(b,32,4,4,4))[:,0]

def mesh_loss(logits,target):
    # Balance sparse occupancy and overlap without altering ground-truth labels.
    pos=(target.sum()+1);neg=target.numel()-target.sum()+1
    weight=(neg/pos).clamp(1,20)
    bce=F.binary_cross_entropy_with_logits(logits,target,pos_weight=weight)
    prob=logits.sigmoid()
    dice=1-(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
    return bce+dice
