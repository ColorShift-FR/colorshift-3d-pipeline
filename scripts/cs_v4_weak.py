"""Weak photo-only losses. Camera and metric scale are NOT observed.
Only a visible photograph and approximate foreground mask supervise the real branch.
A procedural, exactly paired prior is replayed to limit geometric collapse.
"""
import math
import torch
import torch.nn.functional as F
from cs_v4_models import cameras,all_views,pose_features,photo_loss,VIEWS20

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

def photo_match(model,refs,target):
    """Select the closest estimated target pose without declaring it the real camera."""
    refposes=pose_features(None)[None,None].to(refs.device)
    target=canonical(target)
    with torch.no_grad():
        predictions=all_views(model,refs,refposes)[0]
        errors=[photo_loss(canonical(t)[None,None],target[None,None]).item() for t in predictions]
        chosen=min(range(20),key=errors.__getitem__)
    return chosen,target,refposes

def weak_photo_loss(model,refs,target):
    idx,target,refposes=photo_match(model,refs,target)
    predicted=model(refs,cameras(refs.device)[None,idx:idx+1],refposes)[0,0]
    return photo_loss(canonical(predicted)[None,None],target[None,None])

def project(probabilities,az,el,size=48):
    """Differentiable orthographic silhouette of a 32^3 occupancy grid."""
    if probabilities.ndim!=4:raise ValueError('BXYZ expected')
    device=probabilities.device;dtype=probabilities.dtype
    axis=torch.linspace(-.56,.56,size,device=device,dtype=dtype)
    depth=torch.linspace(-.8,.8,48,device=device,dtype=dtype)
    d,y,x=torch.meshgrid(depth,axis.flip(0),axis,indexing='ij')
    a,e=math.radians(az),math.radians(el)
    normal=torch.tensor([math.cos(a)*math.cos(e),math.sin(a)*math.cos(e),math.sin(e)],device=device,dtype=dtype)
    right=torch.tensor([-math.sin(a),math.cos(a),0],device=device,dtype=dtype)
    up=torch.tensor([-math.cos(a)*math.sin(e),-math.sin(a)*math.sin(e),math.cos(e)],device=device,dtype=dtype)
    xyz=d[...,None]*normal+x[...,None]*right+y[...,None]*up
    # grid_sample expects W,H,D = Z,Y,X for our B,X,Y,Z array.
    grid=xyz.flip(-1)[None].expand(len(probabilities),-1,-1,-1,-1)*2
    sampled=F.grid_sample(probabilities[:,None],grid,mode='bilinear',padding_mode='zeros',align_corners=True)
    return sampled[:,0].amax(dim=1)

def weak_mesh_loss(mesh,photo,refs,target):
    with torch.no_grad():
        poses=pose_features(None)[None,None].to(refs.device)
        views=all_views(photo,refs,poses)
    vox=mesh(views).sigmoid()
    target=canonical((target[3:4]+1)/2,size=48)
    with torch.no_grad():
        scores=[mask_loss(canonical(project(vox.detach(),*v),size=48),target).item() for v in VIEWS20]
        selected=min(range(20),key=scores.__getitem__)
    prediction=canonical(project(vox,*VIEWS20[selected]),size=48)
    # Weak view fitting is not a target occupancy. Replay true procedural geometry.
    return mask_loss(prediction,target)+.02*vox.mean()
