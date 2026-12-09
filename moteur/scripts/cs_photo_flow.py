"""ColorShift Photo V2: original low-resolution conditional flow, no external weights.
Experimental unknown-camera generation; not a replacement for the calibrated production model.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from cs_models import ConditionalBlock,TEXT_SIZE

SIZE=64
FLOW_VERSION=1

class CSPhotoFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens=nn.Embedding(257,16,padding_idx=0)
        self.condition=nn.Sequential(nn.Linear(TEXT_SIZE*16+4,128),nn.SiLU(),nn.Linear(128,128))
        self.a=ConditionalBlock(3,32)
        self.b=ConditionalBlock(32,64)
        self.c=ConditionalBlock(64,96)
        self.d=ConditionalBlock(96,96)
        # Entire 8x8 spatial layout contributes to every position through a learned dense bottleneck.
        self.global_context=nn.Sequential(nn.Flatten(),nn.Linear(96*8*8,256),nn.SiLU(),nn.Linear(256,96*8*8))
        self.global_condition=nn.Linear(128,96*8*8)
        self.mid=ConditionalBlock(96,96)
        self.up1=ConditionalBlock(192,96)
        self.up2=ConditionalBlock(160,64)
        self.up3=ConditionalBlock(96,32)
        self.out=nn.Conv2d(32,3,3,padding=1)
    def forward(self,x,t,tokens):
        tt=torch.stack((t,torch.sin(math.pi*t),torch.cos(math.pi*t),torch.sin(2*math.pi*t)),dim=1)
        cond=self.condition(torch.cat((self.tokens(tokens).flatten(1),tt),dim=1))
        a=self.a(x,cond);b=self.b(F.avg_pool2d(a,2),cond)
        c=self.c(F.avg_pool2d(b,2),cond);d=self.d(F.avg_pool2d(c,2),cond)
        z=self.mid(d+self.global_context(d).reshape_as(d)+self.global_condition(cond).reshape_as(d),cond)
        z=self.up1(torch.cat((F.interpolate(z,size=c.shape[-2:],mode='nearest'),c),dim=1),cond)
        z=self.up2(torch.cat((F.interpolate(z,size=b.shape[-2:],mode='nearest'),b),dim=1),cond)
        z=self.up3(torch.cat((F.interpolate(z,size=a.shape[-2:],mode='nearest'),a),dim=1),cond)
        return self.out(z)

def target_rgb(images):
    return F.interpolate(images[:,:3],size=(SIZE,SIZE),mode='area').clamp(-1,1)

def flow_loss(model,images,tokens):
    target=target_rgb(images)
    noise=torch.randn_like(target)
    t=torch.rand(len(target),device=target.device)
    # Include near-pure-noise inputs frequently, where the global shape must be inferred.
    t=torch.where(torch.rand_like(t)<.25,t*.2,t)
    w=t[:,None,None,None]
    mixed=(1-w)*noise+w*target
    velocity=model(mixed,t,tokens)
    wanted=target-noise
    estimate=mixed+(1-w)*velocity
    coarse=sum(F.l1_loss(F.avg_pool2d(estimate,s),F.avg_pool2d(target,s)) for s in (4,8,16))/3
    return F.mse_loss(velocity,wanted)+.5*coarse

@torch.inference_mode()
def generate(model,tokens,seed,steps=24):
    if steps<1:raise ValueError('steps must be positive')
    device=tokens.device;g=torch.Generator(device=device).manual_seed(seed)
    x=torch.randn((len(tokens),3,SIZE,SIZE),generator=g,device=device)
    # Heun integration from pure Gaussian noise; training and sampling use the same path.
    for i in range(steps):
        t=torch.full((len(x),),i/steps,device=device)
        v=model(x,t,tokens)
        pred=x+v/steps
        if i+1<steps:
            v2=model(pred,t+1/steps,tokens)
            x=x+(v+v2)/(2*steps)
        else:x=pred
    if not torch.isfinite(x).all():raise ValueError('Nonfinite generated photo')
    return (x.clamp(-1,1)+1)/2

def visual_features(images):
    """Fixed multiscale image statistics, not a learned identity or realism classifier."""
    if images.ndim!=4 or images.shape[1]!=3 or not torch.isfinite(images).all():raise ValueError('Invalid images')
    x=images.float().clamp(0,1)
    low=F.adaptive_avg_pool2d(x,(4,4)).flatten(1)
    mid=F.adaptive_avg_pool2d(x,(8,8))
    # Compare coarse spatial structure, contrast, and high frequency separately.
    def rough(v):
        return torch.cat(((v[:,:,:,1:]-v[:,:,:,:-1]).abs().mean((2,3)),(v[:,:,1:,:]-v[:,:,:-1,:]).abs().mean((2,3))),dim=1)
    smooth=F.avg_pool2d(x,4)
    detail=(x-F.interpolate(smooth,size=x.shape[-2:],mode='bilinear',align_corners=False)).abs().mean((2,3))
    return torch.cat((low,mid.flatten(1),x.std((2,3),unbiased=False)*2,rough(mid)*3,rough(x)*2,detail*4),dim=1)

def visual_distance(generated,reference):
    """Symmetric distribution proxy on held-out images, lower is better; no exact pose assumption."""
    a,b=visual_features(generated),visual_features(reference)
    if not len(a) or not len(b):raise ValueError('Empty image sample')
    distances=torch.cdist(a,b,p=1)/a.shape[1]
    # Both directions discourage collapse to one example; additional high-frequency statistic.
    coverage=(distances.min(0).values.mean()+distances.min(1).values.mean())/2
    def noise_level(v):
        return (v-F.interpolate(F.avg_pool2d(v,4),size=v.shape[-2:],mode='bilinear',align_corners=False)).abs().mean()
    noise=(noise_level(generated)-noise_level(reference)).abs()
    return float((coverage+.5*noise).item())
