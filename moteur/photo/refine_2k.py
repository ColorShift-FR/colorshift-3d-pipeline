"""Native-scale supervision for a learned, pose-conditioned progressive refiner.
Training uses original-resolution target patches; inference tiles limit GPU memory.
"""
import torch
from torch import nn
import torch.nn.functional as F

LEVELS=(512,1024,2048)
class RefineStage(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(8,24,3,padding=1),nn.SiLU(),
            nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,16,3,padding=1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.capacity=nn.Sequential(nn.Conv2d(8,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,16,3,padding=1))
        nn.init.zeros_(self.capacity[-1].weight);nn.init.zeros_(self.capacity[-1].bias)
    def forward(self,x,pose):
        condition=pose[:,:,None,None].expand(-1,-1,*x.shape[-2:])
        inp=torch.cat([x,condition],1)
        residual=F.pixel_shuffle(self.net(inp)+self.capacity(inp),2)
        y=F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)+residual
        a=y[:,3:4].clamp(-1,1)
        return torch.cat([torch.minimum(y[:,:3].clamp(-1,1),a),a],1)

def cascade(model,x,pose,level,start=0):
    for stage in model.hr_stages[start:level]:x=stage(x,pose)
    return x

def detail_loss(pred,t):
    from photo.losses_v5 import detail_fidelity
    fg=(t[:,3:4]+1)/2
    loss=F.l1_loss(pred,t)+((pred[:,:3]-t[:,:3]).abs()*fg).mean()
    for d in (-1,-2):
        dp,dt=torch.diff(pred,dim=d),torch.diff(t,dim=d)
        loss=loss+.5*F.l1_loss(dp,dt)+.25*F.l1_loss(dp.abs(),dt.abs())
    return loss+.5*detail_fidelity(pred,t)

def patch_loss(model,base,pose,target,rng,baseline=False,last_only=False,joint=False,patches=1,full_512=False):
    """One native target patch per eligible level, with matching lower-res context."""
    native=target.shape[-1]
    if native not in LEVELS:return base.new_zeros(()),0
    target=target.detach().cpu()
    base_size=base.shape[-1]
    if base_size not in (256,512) or base.shape[-2]!=base_size:raise ValueError('Expected 256 or native 512 base')
    start=1 if base_size==512 else 0
    if not joint or baseline:base=base.detach()
    losses=[];level_count=0
    # Foreground-biased deterministic sampling, independently of predictions.
    alpha=F.interpolate(target[None,3:4],size=(base_size,base_size),mode='area')[0,0]
    points=torch.nonzero(alpha>.5)
    if not len(points):return base.new_zeros(()),0
    # Half of native patch choices favor actual visible details, rather than
    # repeatedly selecting smooth paint. Candidate and baseline use the same RNG.
    rgb=F.interpolate(target[None,:3],size=(base_size,base_size),mode='area')[0]
    energy=torch.zeros_like(alpha)
    energy[:,1:]+=(rgb[:,:,1:]-rgb[:,:,:-1]).abs().mean(0)
    energy[1:,:]+=(rgb[:,1:,:]-rgb[:,:-1,:]).abs().mean(0)
    values=energy[points[:,0],points[:,1]]
    rich=points[values>=values.median()]
    for level,size in enumerate(LEVELS,1):
        if native<size:break
        if level==1 and (full_512 or start==1):
            pred=base if start==1 else (F.interpolate(base,scale_factor=2,mode='bilinear',align_corners=False) if baseline else cascade(model,base,pose,1))
            t=F.interpolate(target[None],size=(512,512),mode='area').to(pred.device)
            losses.append(detail_loss(pred,t));level_count=level
            continue
        level_losses=[]
        for _ in range(patches):
            pool=rich if len(rich) and rng.random()<.5 else points
            cy,cx=pool[rng.randrange(len(pool))].tolist()
            width=48*(base_size//256);half=width//2
            y=max(0,min(base_size-width,cy-half));x=max(0,min(base_size-width,cx-half))
            scale=2**(level-start);halo=16*(base_size//256)
            y0=max(0,y-halo);x0=max(0,x-halo);y1=min(base_size,y+width+halo);x1=min(base_size,x+width+halo)
            low=base[:,:,y0:y1,x0:x1]
            pred=F.interpolate(low,scale_factor=scale,mode='bilinear',align_corners=False) if baseline else cascade(model,low,pose,level,start=start)
            oy=(y-y0)*scale;ox=(x-x0)*scale;n=width*scale
            pred=pred[:,:,oy:oy+n,ox:ox+n]
            step=native//base_size
            t=target[None,:,y*step:(y+width)*step,x*step:(x+width)*step]
            if t.shape[-1]!=n:t=F.interpolate(t,size=(n,n),mode='area')
            level_losses.append(detail_loss(pred,t.to(pred.device)))
        losses.append(torch.stack(level_losses).mean());level_count=level
    return (losses[-1] if last_only else torch.stack(losses).mean()),level_count

@torch.no_grad()
def render_2k(model,base,pose,tile=48):
    """Assemble a 2048 square from trained stages, with overlap and no full-frame GPU allocation."""
    size=base.shape[-1]
    if size not in (256,512) or base.shape!=(1,4,size,size):raise ValueError('Expected one 256 or 512px RGBA base')
    start=1 if size==512 else 0
    scale=2048//size;tile=tile*(size//256)
    result=torch.empty((4,2048,2048),dtype=torch.float32,device='cpu')
    halo=16*(size//256)
    for y in range(0,size,tile):
        for x in range(0,size,tile):
            h=min(tile,size-y);w=min(tile,size-x)
            y0=max(0,y-halo);x0=max(0,x-halo);y1=min(size,y+h+halo);x1=min(size,x+w+halo)
            p=cascade(model,base[:,:,y0:y1,x0:x1],pose,3,start=start)[0]
            a=(y-y0)*scale;b=(x-x0)*scale
            result[:,y*scale:(y+h)*scale,x*scale:(x+w)*scale]=p[:,a:a+h*scale,b:b+w*scale].float().cpu()
    return result
