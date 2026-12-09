"""Conservative metric-scale foreground crop for ground-supported 3DRealCar scans.
Geometry-only heuristic, not semantic segmentation or proof of a complete vehicle.
"""
import numpy as np
from collections import defaultdict,deque

CELL=.18

def ground_level(points,triangles):
    p=np.asarray(points,dtype=np.float64)
    t=np.asarray(triangles,dtype=np.int64)
    if p.ndim!=2 or p.shape[1]!=3 or t.ndim!=2 or t.shape[1]!=3 or len(t)<100:
        raise ValueError('Insufficient scan geometry')
    if not np.isfinite(p).all():raise ValueError('Insufficient finite mesh vertices')
    if len(t)>300000:
        t=t[np.linspace(0,len(t)-1,300000,dtype=int)]
    v=p[t]
    cross=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
    area=np.linalg.norm(cross,axis=1)*.5
    z=v[:,:,2].mean(1)
    zmin,zmax=np.percentile(p[:,2],[.5,99.5])
    flat=(area>1e-10)&(np.abs(cross[:,2])>=1.88*area)&(z<=zmin+.30*(zmax-zmin))
    if flat.sum()<15:return None,{'reason':'insufficient_low_flat_faces'}
    # Weighted support for a plane, using a local height band rather than exact coplanarity.
    q=np.floor(z[flat]/.04).astype(np.int64)
    u,inv=np.unique(q,return_inverse=True)
    weights=np.bincount(inv,weights=area[flat])
    candidates=[]
    for i,k in enumerate(u):
        near=np.abs(u-k)<=1
        support=float(weights[near].sum())
        candidates.append((support,int(k)))
    support,k=max(candidates)
    mask=flat&(np.abs(np.floor(z/.04)-k)<=1)
    fraction=support/max(float(area.sum()),1e-8)
    audit={'support_sample_area':support,'support_fraction':fraction,'flat_faces':int(mask.sum())}
    # Absolute area is evaluated against sample area and ratio; avoid guessing
    # a floor from tiny contact patches or a small number of large triangles.
    if fraction<.12 or support<.8 or mask.sum()<15:
        audit['reason']='weak_ground_plane'
        return None,audit
    level=float(np.average(z[mask],weights=area[mask]))
    audit['level']=level
    return level,audit

def components(cells):
    remaining=set(cells)
    result=[]
    # Close at most one missing grid cell; does not merge distant parked cars.
    offsets=[(a,b) for a in range(-2,3) for b in range(-2,3) if 0<a*a+b*b<=4]
    while remaining:
        seed=min(remaining);remaining.remove(seed);queue=deque([seed]);comp=[seed]
        while queue:
            x,y=queue.popleft()
            for a,b in offsets:
                n=(x+a,y+b)
                if n in remaining:
                    remaining.remove(n);queue.append(n);comp.append(n)
        result.append(comp)
    return result

def estimate_crop(points,ground):
    p=np.asarray(points,dtype=np.float64)
    elevated=p[(p[:,2]>ground+.18)&(p[:,2]<ground+3.2)]
    if len(elevated)<100:raise ValueError('No reliable foreground vehicle')
    origin=elevated[:,:2].min(0)
    grid=np.floor((elevated[:,:2]-origin)/CELL).astype(np.int64)
    buckets=defaultdict(list)
    for i,(x,y) in enumerate(grid):buckets[(int(x),int(y))].append(i)
    # Ignore tiny isolated points. The resulting component must be supported
    # by enough distinct grid cells and car-like horizontal/vertical extents.
    populated={k for k,v in buckets.items() if len(v)>=2}
    options=[];audit=[]
    for comp in components(populated):
        if len(comp)<35:continue
        idx=[i for key in comp for i in buckets[key]]
        if len(idx)<100:continue
        pts=elevated[idx]
        center=np.median(pts[:,:2],axis=0)
        xy=pts[:,:2]-center
        vals,vecs=np.linalg.eigh(np.cov(xy,rowvar=False))
        if vals[0]<=0 or vals[1]/vals[0]<1.35:continue
        axis=vecs[:,1]
        if axis[0]<0:axis=-axis
        R=np.stack([axis,[-axis[1],axis[0]]])
        local=xy@R.T
        lo,hi=np.percentile(local,[.2,99.8],axis=0)
        l,w=hi-lo
        height=float(np.percentile(pts[:,2],99.8)-ground)
        if not (2.3<=l<=6.9 and 1.1<=w<=2.9 and .85<=height<=3.15 and 1.4<=l/w<=4.2 and .35<=height/w<=1.9):continue
        # Reject components whose tails are too far outside the robust body.
        actual=np.ptp(local,axis=0)
        if np.any(actual/np.maximum(hi-lo,.001)>1.28):continue
        density=len(comp)*CELL**2/max(l*w,.001)
        if density<.22:continue
        score=float(len(comp))*min(1.0,density/.65)
        item={'length':float(l),'width':float(w),'height':height,'cells':len(comp),'vertices':len(idx),'score':score,'density':float(density)}
        audit.append(item)
        options.append((score,center,R,lo,hi,height,item))
    if not options:
        print('CS_FOREGROUND_CANDIDATES: '+__import__('json').dumps(audit),flush=True)
        raise ValueError('No reliable foreground vehicle')
    options.sort(key=lambda x:x[0],reverse=True)
    if len(options)>1 and options[1][0]>.55*options[0][0]:raise ValueError('Multiple plausible foreground vehicles')
    score,center,R,lo,hi,height,item=options[0]
    # Keep a generous margin for bumpers and wheels below the elevated section.
    # Faces outside the crop are discarded, not remeshed.
    margin=np.array([.30,.22])
    return {'center':center,'rotation':R,'lo':lo-margin,'hi':hi+margin,'ground':float(ground),'top':float(ground+height+.18),'audit':{'selected':item,'candidates':audit,'method':'ground_plane_and_elevated_component','semantic_verified':False}}

def vertex_inside(points,crop):
    p=np.asarray(points,dtype=np.float64)
    xy=(p[:,:2]-crop['center'])@crop['rotation'].T
    return ((xy>=crop['lo'])&(xy<=crop['hi'])).all(1)&(p[:,2]>=crop['ground']-.08)&(p[:,2]<=crop['top'])

def face_keep(points,triangles,crop):
    p=np.asarray(points,dtype=np.float64);t=np.asarray(triangles,dtype=np.int64)
    inside=vertex_inside(p,crop)
    v=p[t]
    # Remove low planar ground, preserve rising wheel and body surfaces.
    c=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
    norm=np.linalg.norm(c,axis=1)
    near=(np.abs(v[:,:,2]-crop['ground'])<=.065).all(1)
    floor=near&(np.abs(c[:,2])>=.91*norm)
    return inside[t].all(1)&~floor&(norm>1e-12)

def choose_foreground(points,triangles):
    floor,audit=ground_level(points,triangles)
    if floor is None:return None,{'ground':audit,'method':'no_supported_ground_plane'}
    crop=estimate_crop(points,floor)
    crop['audit']['ground']=audit
    return crop,crop['audit']
