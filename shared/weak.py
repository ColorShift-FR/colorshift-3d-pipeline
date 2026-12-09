"""Shared weak-view normalization and mask loss."""
import torch
import torch.nn.functional as F
def canonical(x,size=64,threshold=.25):
    """Centrally fit a single RGBA or mask tensor preserving aspect ratio.
    Bounding box is detached; interpolation inside it remains differentiable.
    """
    if x.ndim!=3:raise ValueError('CHW expected')
    alpha=x[-1].detach()
    # Mask-only inputs are in [0,1]; RGBA is normalized [-1,1].
    rgba=x.shape[0]==4
    if rgba:alpha=(alpha+1)/2
    idx=torch.nonzero(alpha>threshold)
    if len(idx):
        lo=idx.min(0).values.tolist();hi=(idx.max(0).values+1).tolist()
        x=x[:,lo[0]:hi[0],lo[1]:hi[1]]
    h,w=x.shape[-2:];scale=(size*.75)/max(h,w)
    nh=max(1,int(round(h*scale)));nw=max(1,int(round(w*scale)))
    res=F.interpolate(x[None],size=(nh,nw),mode='bilinear',align_corners=False)[0]
    left=(size-nw)//2;top=(size-nh)//2
    return F.pad(res,(left,size-nw-left,top,size-nh-top),value=-1. if rgba else 0.)

def mask_loss(pred,target):
    return F.l1_loss(pred,target)+1-(2*(pred*target).sum()+1)/((pred+target).sum()+1)

