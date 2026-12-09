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
    return 2.5*rgb+comp+3*edge+1.5*texture+.65*mask
def angle_loss(pred,target):
    # Compare differences between actual calibrated targets; not arbitrary diversity.
    p=resize(pred,64);t=resize(target,64)
    return F.l1_loss(p[0]-p[1],t[0]-t[1])
@torch.no_grad()
def view_quality(views):
    if views.ndim!=4 or views.shape[:2]!=(20,4) or not torch.isfinite(views).all():return {'passed':False,'diversity':0.,'detail':0.,'framing':False}
    v=resize(views,128);rgb,a=rgb_alpha(v);rgb=rgb.clamp(0,1);mask=a>.5
    area=mask.float().mean((1,2,3))
    framing=bool(((area>.035)&(area<.85)).all() and not (mask[:,:,0,:].any() or mask[:,:,-1,:].any() or mask[:,:,:,0].any() or mask[:,:,:,-1].any()))
    pairs=[(0,14),(3,15),(0,12),(3,13),(6,9)]
    diversity=float(torch.stack([(v[i]-v[j]).abs().mean() for i,j in pairs]).mean())
    # Interior RGB edges only; the silhouette itself cannot supply the detail score.
    dx,dy=gradients(rgb);mx=mask[:,:,:,1:]&mask[:,:,:,:-1];my=mask[:,:,1:,:]&mask[:,:,:-1,:]
    detail=float(((dx.abs()*mx).sum()+(dy.abs()*my).sum())/(3*(mx.sum()+my.sum()).clamp_min(1)))
    return {'passed':framing and diversity>=.025 and detail>=.012,'diversity':diversity,'detail':detail,'framing':framing}
