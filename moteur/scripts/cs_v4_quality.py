"""Approximate orthographic occupancy/silhouette consistency, not identity certification."""
import math
import numpy as np
from PIL import Image,ImageFilter
from cs_v3_models import VIEWS20
def projected_mask(occupancy,az,el,size=64):
    vox=np.asarray(occupancy)
    if vox.ndim!=3 or len(set(vox.shape))!=1 or size<16:raise ValueError('Invalid occupancy grid')
    points=np.argwhere(vox>.5).astype(np.float64)/(vox.shape[0]-1)-.5
    a,e=math.radians(az),math.radians(el)
    right=np.array([-math.sin(a),math.cos(a),0])
    up=np.array([-math.cos(a)*math.sin(e),-math.sin(a)*math.sin(e),math.cos(e)])
    xy=np.stack([points@right,-points@up],1)/1.12*size+(size-1)/2
    ij=np.rint(xy).astype(int)
    inside=((ij>=0)&(ij<size)).all(1);ij=ij[inside]
    mask=np.zeros((size,size),dtype=np.uint8)
    mask[ij[:,1],ij[:,0]]=255
    # A voxel has finite projected footprint. Coarse approximation only.
    width=max(3,2*int(round(size/(1.12*(vox.shape[0]-1))/2))+1)
    return np.asarray(Image.fromarray(mask).filter(ImageFilter.MaxFilter(width)))>0
def check_consistency(occupancy,views,min_iou=.42,mean_iou=.60,camera_views=VIEWS20):
    # views are normalized premultiplied RGBA tensors (20,4,H,W).
    arr=np.asarray(views)
    if arr.ndim!=4 or arr.shape[:2]!=(len(camera_views),4):raise ValueError('Twenty ordered RGBA views required')
    scores=[]
    for i,(az,el) in enumerate(camera_views):
        predicted=projected_mask(occupancy,az,el)
        mask=np.asarray(Image.fromarray(((arr[i,3]+1)*127.5).clip(0,255).astype(np.uint8)).resize((64,64),Image.Resampling.BOX))>127
        union=(predicted|mask).sum()
        scores.append(float((predicted&mask).sum()/max(int(union),1)))
    return {'method':'coarse_occupancy_projection','min_iou':min(scores),'mean_iou':float(np.mean(scores)),'view_iou':scores,'passed':min(scores)>=min_iou and np.mean(scores)>=mean_iou,'identity_verified':False}
