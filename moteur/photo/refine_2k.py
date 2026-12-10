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

def cascade(model,x,pose,level):
    for stage in model.hr_stages[:level]:x=stage(x,pose)
    return x

def detail_loss(pred,t):
    fg=(t[:,3:4]+1)/2
    loss=F.l1_loss(pred,t)+((pred[:,:3]-t[:,:3]).abs()*fg).mean()
    for d in (-1,-2):
        dp,dt=torch.diff(pred,dim=d),torch.diff(t,dim=d)
        loss=loss+.5*F.l1_loss(dp,dt)+.25*F.l1_loss(dp.abs(),dt.abs())
    return loss

def patch_loss(model,base,pose,target,rng,baseline=False,last_only=False,joint=False,patches=1,full_512=False):
    """One native target patch per eligible level, with matching lower-res context."""
    native=target.shape[-1]
    if native not in LEVELS:return base.new_zeros(()),0
    target=target.detach().cpu()
    if not joint or baseline:base=base.detach()
    losses=[];level_count=0
    # Foreground-biased deterministic sampling, independently of predictions.
    alpha=F.interpolate(target[None,3:4],size=(256,256),mode='area')[0,0]
    points=torch.nonzero(alpha>.5)
    if not len(points):return base.new_zeros(()),0
    for level,size in enumerate(LEVELS,1):
        if native<size:break
        if level==1 and full_512:
            pred=F.interpolate(base,scale_factor=2,mode='bilinear',align_corners=False) if baseline else cascade(model,base,pose,1)
            t=F.interpolate(target[None],size=(512,512),mode='area').to(pred.device)
            losses.append(detail_loss(pred,t));level_count=level
            continue
        level_losses=[]
        for _ in range(patches):
            cy,cx=points[rng.randrange(len(points))].tolist()
            y=max(0,min(208,cy-24));x=max(0,min(208,cx-24))
            scale=2**level;halo=16
            y0=max(0,y-halo);x0=max(0,x-halo);y1=min(256,y+48+halo);x1=min(256,x+48+halo)
            low=base[:,:,y0:y1,x0:x1]
            pred=F.interpolate(low,scale_factor=scale,mode='bilinear',align_corners=False) if baseline else cascade(model,low,pose,level)
            oy=(y-y0)*scale;ox=(x-x0)*scale;n=48*scale
            pred=pred[:,:,oy:oy+n,ox:ox+n]
            t=target[None,:,y*(native//256):(y+48)*(native//256),x*(native//256):(x+48)*(native//256)]
            if t.shape[-1]!=n:t=F.interpolate(t,size=(n,n),mode='area')
            level_losses.append(detail_loss(pred,t.to(pred.device)))
        losses.append(torch.stack(level_losses).mean());level_count=level
    return (losses[-1] if last_only else torch.stack(losses).mean()),level_count

@torch.no_grad()
def render_2k(model,base,pose,tile=48):
    """Assemble a 2048 square from trained stages, with overlap and no full-frame GPU allocation."""
    if base.shape!=(1,4,256,256):raise ValueError('Expected one 256px RGBA base')
    result=torch.empty((4,2048,2048),dtype=torch.float32,device='cpu')
    halo=16
    for y in range(0,256,tile):
        for x in range(0,256,tile):
            h=min(tile,256-y);w=min(tile,256-x)
            y0=max(0,y-halo);x0=max(0,x-halo);y1=min(256,y+h+halo);x1=min(256,x+w+halo)
            p=cascade(model,base[:,:,y0:y1,x0:x1],pose,3)[0]
            a=(y-y0)*8;b=(x-x0)*8
            result[:,y*8:(y+h)*8,x*8:(x+w)*8]=p[:,a:a+h*8,b:b+w*8].float().cpu()
    return result
