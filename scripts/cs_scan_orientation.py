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


def estimate_frame(points):
    """Test possible up axes in imported world coordinates, not only Blender Z.
    Return a proper 3D rotation and auditable candidate scores. Orientation is provisional.
    """
    p=np.asarray(points,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<100 or not np.isfinite(p).all():
        raise ValueError('Insufficient finite mesh vertices')
    p=p-np.median(p,axis=0)
    candidates=[]
    audit=[]
    # Start with imported Z, then Y and X. Test both signs. The point
    # cloud itself, not the OBJ extension, determines the plausible frame.
    for i in (2,1,0):
        for sign in (1,-1):
            up=np.eye(3)[i]*sign
            h=np.eye(3)[(i+1)%3]
            side=np.cross(up,h)
            basis=np.stack([h,side,up])
            q=p@basis.T
            label=('+' if sign==1 else '-')+'XYZ'[i]
            try:
                angle,_=estimate(q)
            except ValueError as exc:
                audit.append(dict(up=label,accepted=False,reason=str(exc),raw_extents=np.ptp(q,axis=0).tolist()))
                continue
            c,s=np.cos(angle),np.sin(angle)
            yaw=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            rotation=yaw@basis
            aligned=p@rotation.T
            dims=np.ptp(aligned,axis=0)
            l,w,height=dims
            # A passenger vehicle is normally longer than it is wide and
            # wider than it is high. Roof cross-section is usually narrower
            # than the lower body. Soft preferences, not identity proof.
            z=(aligned[:,2]-aligned[:,2].min())/height
            def width(mask):
                if mask.sum()<20:return None
                return float(np.percentile(aligned[mask,1],95)-np.percentile(aligned[mask,1],5))/w
            top=width(z>.78);bottom=width(z<.35)
            roof_score=0 if top is None or bottom is None else float(np.clip(bottom-top,-.6,.6))
            score=-abs(float(np.log((l/w)/2.45)))-1.4*abs(float(np.log((height/w)/.82)))+1.5*roof_score
            # Stable tie preference for standard imported upright frame.
            if i==2 and sign==1:score+=.04
            item=dict(up=label,accepted=True,dimensions=dims.tolist(),score=score,roof_proxy=roof_score)
            audit.append(item);candidates.append((score,rotation,item))
    if not candidates:
        print('CS_ORIENTATION_CANDIDATES: '+__import__('json').dumps(audit),flush=True)
        raise ValueError('No plausible 3D vehicle orientation')
    score,rotation,best=max(candidates,key=lambda x:x[0])
    return rotation,dict(method='multi_axis_pca',selected=best,candidates=audit,heading_verified=False,up_verified=False)
