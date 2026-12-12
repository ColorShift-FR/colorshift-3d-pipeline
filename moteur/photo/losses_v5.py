"""Appearance losses and anti-collapse diagnostics (not learned perceptual scores)."""
import torch
import torch.nn.functional as F
from shared.weak import canonical
def resize(t,size):
    return F.interpolate(t,size=(size,size),mode='bilinear',align_corners=False)
def rgb_alpha(t):
    x=(t+1)/2;a=x[:,3:4];return x[:,:3]/a.clamp_min(.03),a
def gradients(x):
    return x[:,:,:,1:]-x[:,:,:,:-1],x[:,:,1:,:]-x[:,:,:-1,:]
def appearance(pred,target,align=False):
    if align:
        # Unknown camera: compare only normalized single-view appearance.
        pred=torch.stack([canonical(x,128) for x in pred]);target=torch.stack([canonical(x,128) for x in target])
    elif pred.shape[-1]!=target.shape[-1]:pred=resize(pred,target.shape[-1])
    p,pa=rgb_alpha(pred);t,ta=rgb_alpha(target);p=p.clamp(0,1);t=t.clamp(0,1)
    fg=ta
    rgb=((p-t).abs()*fg).sum()/(3*fg.sum().clamp_min(1))
    composite_p=p*pa+.5*(1-pa);composite_t=t*ta+.5*(1-ta)
    comp=F.l1_loss(composite_p,composite_t)
    edge=0.
    for scale in (1,2,4):
        a,b=composite_p,composite_t
        if scale>1:a,b=F.avg_pool2d(a,scale),F.avg_pool2d(b,scale)
        edge+=sum(F.l1_loss(x,y) for x,y in zip(gradients(a),gradients(b)))/3
    # Foreground contrast rewards actual texture rather than uniform paint blobs.
    def contrast(x,m):
        mu=(x*m).sum((-1,-2),keepdim=True)/m.sum((-1,-2),keepdim=True).clamp_min(1)
        return (((x-mu).square()*m).sum((-1,-2))/m.sum((-1,-2)).clamp_min(1)+1e-6).sqrt()
    texture=F.l1_loss(contrast(p,fg),contrast(t,fg))
    mask=F.l1_loss(pa,ta)+1-(2*(pa*ta).sum()+1)/(pa.sum()+ta.sum()+1)
    # Match local interior gradients and their amplitude, not only the outer contour.
    interior=(ta>.8).float()
    local=0.
    for scale in (1,2,4):
        pp,tt,mm=p,t,interior
        if scale>1:
            pp,tt,mm=(F.avg_pool2d(v,scale) for v in (pp,tt,mm))
        for dp,dt,w in zip(gradients(pp),gradients(tt),
                (mm[:,:,:,1:]*mm[:,:,:,:-1],mm[:,:,1:,:]*mm[:,:,:-1,:])):
            local+=(((dp-dt).abs()+.5*(dp.abs()-dt.abs()).abs())*w).sum()/(3*w.sum().clamp_min(1))
    return 2.5*rgb+comp+3*edge+1.5*texture+.45*mask+2*local/3

@torch.no_grad()
def target_quality(pred,target):
    """Single aligned real target, not a proof of pose or identity."""
    p,pa=rgb_alpha(pred);t,ta=rgb_alpha(target)
    p,t=p.clamp(0,1),t.clamp(0,1)
    pm,tm=pa>.5,ta>.5
    iou=float((pm&tm).sum()/(pm|tm).sum().clamp_min(1))
    common=pm&tm
    error=float(((p-t).abs()*common).sum()/(3*common.sum().clamp_min(1))) if common.any() else 1.
    def energy(x,m):
        dx,dy=gradients(x)
        mx=m[:,:,:,1:]&m[:,:,:,:-1];my=m[:,:,1:,:]&m[:,:,:-1,:]
        return ((dx.abs()*mx).sum()+(dy.abs()*my).sum())/(3*(mx.sum()+my.sum()).clamp_min(1))
    ratio=float(energy(p,common)/energy(t,common).clamp_min(.005))
    return dict(iou=iou,rgb_error=error,texture_ratio=ratio)

def labelled_angle_loss(correct,wrong,target):
    # A distant output must not reproduce the observed labelled view as well
    # as its correct camera. Contrast uses the actual target, not arbitrary
    # colour or noise differences between generated images.
    t=resize(target,64)
    good=(resize(correct,64)-t).abs().mean()
    bad=(resize(wrong,64)-t).abs().mean()
    return F.relu(.025+good-bad)

@torch.no_grad()
def labelled_angle_accuracy(correct,wrong,target):
    t=resize(target,64)
    return float((resize(wrong,64)-t).abs().mean()-(resize(correct,64)-t).abs().mean())>=.015

def angle_loss(pred,target):
    # Compare differences between actual calibrated targets; not arbitrary diversity.
    p=resize(pred,64);t=resize(target,64)
    # Ordered target differences plus a margin against the swapped camera labels.
    direct=(p-t).abs().mean()
    swapped=(p-t.flip(0)).abs().mean()
    separation=(t[0]-t[1]).abs().mean()
    return F.l1_loss(p[0]-p[1],t[0]-t[1])+2*F.relu(.5*separation+direct-swapped)

@torch.no_grad()
def pose_accuracy(pred,target):
    p=resize(pred,64);t=resize(target,64)
    gap=(t[0]-t[1]).abs().mean()
    if float(gap)<.01:return None
    direct=(p-t).abs().mean();swapped=(p-t.flip(0)).abs().mean()
    return float(swapped-direct)>=float(.25*gap)
@torch.no_grad()
def view_quality(views):
    if views.ndim!=4 or views.shape[:2]!=(20,4) or not torch.isfinite(views).all():return {'passed':False,'diversity':0.,'detail':0.,'framing':False}
    v=resize(views,128);rgb,a=rgb_alpha(v);rgb=rgb.clamp(0,1);mask=a>.5
    area=mask.float().mean((1,2,3))
    framing=bool(((area>.035)&(area<.85)).all() and not (mask[:,:,0,:].any() or mask[:,:,-1,:].any() or mask[:,:,:,0].any() or mask[:,:,:,-1].any()))
    pairs=[(0,3),(1,4),(2,5),(6,9),(7,10),(8,11),(12,13),(0,14),(3,15),(0,12),(3,13)]
    distances=torch.stack([(v[i]-v[j]).abs().mean() for i,j in pairs])
    diversity=float(distances.mean())
    # Suppress mere brightness/color changes: compare mask and locally normalized luminance.
    lum=(rgb.mean(1,keepdim=True)*a)
    mu=lum.mean((-1,-2),keepdim=True)
    lum=(lum-mu)/lum.std((-1,-2),keepdim=True).clamp_min(.03)
    shape_dist=torch.stack([.5*(a[i]-a[j]).abs().mean()+.1*(lum[i]-lum[j]).abs().mean() for i,j in pairs])
    angle_fraction=float(((distances>=.035)&(shape_dist>=.025)).float().mean())
    # Interior RGB edges only; the silhouette itself cannot supply the detail score.
    dx,dy=gradients(rgb);mx=mask[:,:,:,1:]&mask[:,:,:,:-1];my=mask[:,:,1:,:]&mask[:,:,:-1,:]
    per_view=((dx.abs()*mx).sum((1,2,3))+(dy.abs()*my).sum((1,2,3)))/(3*(mx.sum((1,2,3))+my.sum((1,2,3))).clamp_min(1))
    detail=float(per_view.mean())
    detail_min=float(per_view.min())
    return {'passed':framing and diversity>=.05 and angle_fraction>=.8 and detail>=.015 and detail_min>=.008,
            'diversity':diversity,'angle_fraction':angle_fraction,'detail':detail,'detail_min':detail_min,'framing':framing}

@torch.no_grad()
def silhouette_integrity(mask):
    """Fraction of visible foreground in its largest connected component.
    Bridge at most tiny raster gaps for wheels/antialiasing; count only original pixels.
    """
    import numpy as np
    from scipy.ndimage import binary_dilation,label
    values=[]
    for image in mask.detach().cpu().numpy():
        original=np.asarray(image,dtype=bool).squeeze()
        if not original.any():values.append(0.);continue
        connected,n=label(binary_dilation(original,iterations=1),structure=np.ones((3,3),dtype=bool))
        counts=np.bincount(connected[original],minlength=n+1)
        counts[0]=0
        values.append(float(counts.max()/original.sum()))
    return min(values,default=0.)

@torch.no_grad()
def view_quality9(views):
    # All eight horizontal cameras and the independently predicted top.
    if views.ndim!=4 or views.shape[:2]!=(9,4) or not torch.isfinite(views).all():
        return dict(passed=False,diversity=0.,detail=0.,framing=False,angle_fraction=0.,connected_min=0.)
    v=resize(views,128);rgb,a=rgb_alpha(v);rgb=rgb.clamp(0,1);mask=a>.5
    area=mask.float().mean((1,2,3))
    framing=bool(((area>.035)&(area<.85)).all() and not (mask[:,:,0,:].any() or mask[:,:,-1,:].any() or mask[:,:,:,0].any() or mask[:,:,:,-1].any()))
    # Adjacent views matter too. Do not demand a difference between the
    # mirrored left/right side silhouettes after flipping.
    pairs=[(i,(i+1)%8) for i in range(8)]+[(0,4),(1,3),(5,7),(0,8),(2,8),(4,8),(6,8)]
    distance=torch.stack([(v[i]-v[j]).abs().mean() for i,j in pairs])
    lum=rgb.mean(1,keepdim=True)*a
    lum=(lum-lum.mean((-1,-2),keepdim=True))/lum.std((-1,-2),keepdim=True).clamp_min(.03)
    shape=torch.stack([.5*(a[i]-a[j]).abs().mean()+.1*(lum[i]-lum[j]).abs().mean() for i,j in pairs])
    ok=(distance>=.025)&(shape>=.02)
    dx,dy=gradients(rgb);mx=mask[:,:,:,1:]&mask[:,:,:,:-1];my=mask[:,:,1:,:]&mask[:,:,:-1,:]
    per=((dx.abs()*mx).sum((1,2,3))+(dy.abs()*my).sum((1,2,3)))/(3*(mx.sum((1,2,3))+my.sum((1,2,3))).clamp_min(1))
    fraction=float(ok.float().mean());detail=float(per.mean());minimum=float(per.min());diversity=float(distance.mean())
    connected_min=silhouette_integrity(mask)
    return dict(passed=framing and connected_min>=.90 and bool(ok[-4:].all()) and fraction>=.8 and diversity>=.04 and detail>=.015 and minimum>=.008,
                diversity=diversity,detail=detail,detail_min=minimum,angle_fraction=fraction,framing=framing,connected_min=connected_min)

def calibrated_geometry_loss(pred,target):
    """Match camera-dependent foreground geometry and ordered view changes.
    Differences must agree with the actual calibrated target, not random noise.
    """
    p,t=resize(pred,64),resize(target,64)
    pa,ta=(p[:,3:4]+1)/2,(t[:,3:4]+1)/2
    mask=F.l1_loss(pa,ta)+1-((2*(pa*ta).sum((1,2,3))+1)/(pa.sum((1,2,3))+ta.sum((1,2,3))+1)).mean()
    # Balance foreground and background separately. A sparse front/rear view
    # must not earn a low loss merely by making most of the canvas transparent.
    missed=(ta*(1-pa)).sum((1,2,3))/ta.sum((1,2,3)).clamp_min(1)
    stray=((1-ta)*pa).sum((1,2,3))/(1-ta).sum((1,2,3)).clamp_min(1)
    mask=mask+missed.mean()+stray.mean()
    # Row and column projections preserve length, width, and roof footprint.
    profiles=F.l1_loss(pa.mean(-1),ta.mean(-1))+F.l1_loss(pa.mean(-2),ta.mean(-2))
    changes=[];rank=[]
    for i in range(len(p)):
        for j in range(i+1,len(p)):
            changes.append(F.l1_loss(p[i]-p[j],t[i]-t[j]))
            direct=((p[i]-t[i]).abs().mean()+(p[j]-t[j]).abs().mean())/2
            swapped=((p[i]-t[j]).abs().mean()+(p[j]-t[i]).abs().mean())/2
            rank.append(F.relu(.5*(t[i]-t[j]).abs().mean()+direct-swapped))
    return 2*mask+4*profiles+(torch.stack(changes).mean()+2*torch.stack(rank).mean() if changes else 0.)


def detail_fidelity(pred,target):
    """Match real interior edges, local contrast and fine structure, not noise.
    Normalize by actual target edge energy to avoid background-dominated loss.
    Target must represent the same observed pixels or an explicitly aligned view.
    """
    if pred.shape[-2:]!=target.shape[-2:]:
        pred=F.interpolate(pred,size=target.shape[-2:],mode='bilinear',align_corners=False)
    p,pa=rgb_alpha(pred);t,ta=rgb_alpha(target)
    p,t=p.clamp(0,1),t.clamp(0,1)
    interior=(ta>.85).float()
    # Do not let a transparent prediction escape detail supervision.
    p=p*pa+.5*(1-pa);t=t*ta+.5*(1-ta)
    terms=[]
    for scale in (1,2,4):
        pp,tt,mm=p,t,interior
        if scale>1:pp,tt,mm=(F.avg_pool2d(v,scale) for v in (pp,tt,mm))
        mm=(mm>.95).float()
        for dp,dt,w in zip(gradients(pp),gradients(tt),(mm[:,:,:,1:]*mm[:,:,:,:-1],mm[:,:,1:,:]*mm[:,:,:-1,:])):
            weight=w*(1+4*dt.abs().mean(1,keepdim=True).clamp(0,.5))
            denom=(dt.abs()*weight).sum().detach()+.025*3*weight.sum()+1e-6
            terms.append((((dp-dt).abs()+.5*(dp.abs()-dt.abs()).abs())*weight).sum()/denom)
        # Compare band-pass responses (both sign and magnitude). Blurred
        # regions and hallucinated noise are penalized against the actual target.
        hp=pp-F.avg_pool2d(pp,5,1,2,count_include_pad=False)
        ht=tt-F.avg_pool2d(tt,5,1,2,count_include_pad=False)
        mask=(F.avg_pool2d(mm,5,1,2,count_include_pad=False)>.99).float()
        denom=(ht.abs()*mask).sum().detach()+.015*3*mask.sum()+1e-6
        terms.append(((hp-ht).abs()*mask).sum()/denom)
    return torch.stack(terms).mean()

@torch.no_grad()
def observed_detail_score(pred,target):
    """Error on held-out, exactly paired observed photographs; lower is better."""
    return float(detail_fidelity(pred,target))


def photographic_components(pred,target):
    """Target-relative detail/structure: no fixed wheel or window positions.
    Compare composite RGB, local contrast and regional layout. Empty or smooth
    targets do not force artificial edges. Values are dimensionless errors.
    """
    if pred.shape[-2:]!=target.shape[-2:]:
        pred=F.interpolate(pred,size=target.shape[-2:],mode='bilinear',align_corners=False)
    p,pa=rgb_alpha(pred);t,ta=rgb_alpha(target)
    p=p.clamp(0,1)*pa+.5*(1-pa);t=t.clamp(0,1)*ta+.5*(1-ta)
    m=(ta>.85).float()
    sharp=[];deficit=[];structure=[]
    for scale in (1,2,4):
        pp,tt,mm=p,t,m
        if scale>1:pp,tt,mm=(F.avg_pool2d(v,scale) for v in (pp,tt,mm))
        mm=(mm>.95).float()
        for k in (3,7):
            def local(x):
                mu=F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
                hp=x-mu
                contrast=(F.avg_pool2d(x.square(),k,1,k//2,count_include_pad=False)-mu.square()).clamp_min(0).add(1e-6).sqrt()
                return hp,contrast
            ph,pc=local(pp);th,tc=local(tt)
            w=(F.avg_pool2d(mm,k,1,k//2,count_include_pad=False)>.99).float()
            denom=(tc*w).sum().detach()+.025*3*w.sum()+1e-6
            sharp.append(((ph-th).abs()*w+.5*(pc-tc).abs()*w).sum()/denom)
            deficit.append((F.relu(tc-pc)*w).sum()/denom)
    # Spatial bins compare actual regional appearance (glass, wheels, lamps
    # when present in the target) and foreground coverage, not invented parts.
    for grid in (4,8,16):
        fg=F.adaptive_avg_pool2d(ta,(grid,grid))
        pred_fg=F.adaptive_avg_pool2d(pa,(grid,grid))
        weight=fg.clamp(0,1)
        rgb_p=F.adaptive_avg_pool2d(p*ta,(grid,grid))/fg.clamp_min(.03)
        rgb_t=F.adaptive_avg_pool2d(t*ta,(grid,grid))/fg.clamp_min(.03)
        structure.append(((rgb_p-rgb_t).abs()*weight).sum()/(3*weight.sum().clamp_min(1))+F.l1_loss(pred_fg,fg))
    return torch.stack(sharp).mean(),torch.stack(structure).mean(),torch.stack(deficit).mean()

def photographic_loss(pred,target):
    sharp,structure,deficit=photographic_components(pred,target)
    # Stronger target-relative texture supervision, without changing the decoder
    # or rewarding arbitrary sharpening/noise. Geometry and RGB losses remain.
    return 3*detail_fidelity(pred,target)+2.5*sharp+1.5*structure+1.25*deficit

def paired_view_structure(pred,target):
    """Match changes between calibrated views, never require different views
    to have identical shapes or features. Target order matters."""
    p=resize(pred,64);t=resize(target,64)
    changes=[]
    for i in range(len(p)):
        for j in range(i+1,len(p)):
            changes.append(F.l1_loss(p[i]-p[j],t[i]-t[j]))
    return torch.stack(changes).mean() if changes else p.new_zeros(())
