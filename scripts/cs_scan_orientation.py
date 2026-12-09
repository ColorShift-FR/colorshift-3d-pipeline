"""Provisional anonymous car frame. Geometry only; never verifies model or heading."""
import numpy as np

def estimate(points):
    p=np.asarray(points,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<100 or not np.isfinite(p).all():raise ValueError('Insufficient finite mesh vertices')
    xy=p[:,:2]
    c=np.cov(xy,rowvar=False)
    vals,vecs=np.linalg.eigh(c)
    if vals[0]<=0 or vals[1]/vals[0]<1.5:raise ValueError('No reliable horizontal longitudinal axis')
    v=vecs[:,1]
    # Stable sign, not an actual front label. Try the end farther from high roof vertices.
    t=xy@v;lo,hi=np.percentile(t,[2,98]);span=hi-lo
    if span<=0:raise ValueError('Invalid longitudinal span')
    zlo,zhi=np.percentile(p[:,2],[2,98]);roof=t[p[:,2]>zlo+.75*(zhi-zlo)]
    if len(roof)>20 and abs(float(np.median(roof))-(lo+hi)/2)>.035*span:
        if np.median(roof)>(lo+hi)/2:v=-v
    elif v[0]<0 or (abs(v[0])<1e-8 and v[1]<0):v=-v
    u=np.array([-v[1],v[0]])
    aligned=np.column_stack([xy@v,xy@u,p[:,2]])
    dims=np.ptp(aligned,axis=0)
    if min(dims)<=0:raise ValueError('Degenerate mesh')
    l,w,h=dims
    if not (1.45<=l/w<=4.2 and .38<=h/w<=1.9 and 1.4<=l/h<=7.5):
        raise ValueError('Bounding proportions inconsistent with an isolated upright passenger vehicle')
    # Large bounding extents beyond robust vertex extents suggest stray geometry.
    robust=np.percentile(aligned,99.5,axis=0)-np.percentile(aligned,.5,axis=0)
    if min(robust)<=0 or np.any(dims/robust>1.45):raise ValueError('Possible background or stray geometry')
    return float(-np.arctan2(v[1],v[0])),dims.tolist()
