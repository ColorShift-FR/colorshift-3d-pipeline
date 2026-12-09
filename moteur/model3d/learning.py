"""Weak silhouette projection objective for geometry V4."""
import math
import torch
import torch.nn.functional as F
from cs_v4_models import all_views,pose_features,VIEWS20
from shared.weak import canonical,mask_loss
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
        poses=torch.stack([pose_features(None,i==0) for i in range(refs.shape[1])])[None].to(refs.device)
        views=all_views(photo,refs,poses)
    vox=mesh(views).sigmoid()
    target=canonical((target[3:4]+1)/2,size=48)
    with torch.no_grad():
        scores=[mask_loss(canonical(project(vox.detach(),*v),size=48),target).item() for v in VIEWS20]
        selected=min(range(20),key=scores.__getitem__)
    prediction=canonical(project(vox,*VIEWS20[selected]),size=48)
    # Weak view fitting is not a target occupancy. Replay true procedural geometry.
    return mask_loss(prediction,target)+.02*vox.mean()
