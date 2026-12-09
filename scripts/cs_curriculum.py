"""Candidate-only training variants. Fixed validation/reward and checkpoint architecture stay unchanged."""
import torch
import torch.nn.functional as F
from cs_models import STEPS,schedule,photo_loss,mesh_loss

def plan(stage,rejections):
    # Low learning rates first; alternate loss variant and step size rather than repeat a failed run.
    if stage not in ('photo','mesh') or rejections<0:raise ValueError('Invalid candidate plan')
    variant='silhouette' if stage=='photo' else 'robust_views'
    options=[(variant,5e-5),(variant,2e-5),('standard',2e-5),(variant,1e-5),('standard',5e-5),('standard',1e-5)]
    return options[rejections%len(options)]

def silhouette_loss(model,x,tokens,cameras):
    # Paired reference images supply the target; no generated image becomes its own label.
    # Sample high-noise times more frequently to improve generation from noise.
    b=x.shape[0]
    t=torch.randint(STEPS,(b,),device=x.device)
    high=torch.randint(STEPS//2,STEPS,(b,),device=x.device)
    t=torch.where(torch.rand(b,device=x.device)<.5,high,t)
    _,_,abar=schedule(x.device)
    a=abar[t,None,None,None];eps=torch.randn_like(x);noisy=a.sqrt()*x+(1-a).sqrt()*eps
    pred=model(noisy,t,tokens,cameras)
    noise=F.mse_loss(pred,eps)
    # Estimate the clean alpha channel with bounded inverse-SNR weighting.
    # Coarse pooling measures shape, not individual noise pixels.
    x0=(noisy-(1-a).sqrt()*pred)/a.sqrt().clamp_min(.02)
    alpha=F.avg_pool2d(x0[:,3:4],4)
    target=F.avg_pool2d((x[:,3:4]+1)/2,4).clamp(0,1)
    prob=((alpha+1)/2).clamp(0,1)
    # Use smooth L1 for gradient even outside the [0,1] range, plus soft overlap.
    shape=F.smooth_l1_loss(alpha,2*target-1,reduction='none').mean((1,2,3))
    weight=a.flatten().sqrt().clamp_min(.02)
    dice=1-(2*(prob*target).sum((1,2,3))+1)/((prob+target).sum((1,2,3))+1)
    return noise+.15*(shape*weight).mean()+.10*(dice*weight).mean()

def robust_mesh_loss(model,views,target):
    # Corrupt only training inputs, preserving geometry/cameras and independent labels.
    # Perturb RGB/alpha in a bounded way, never replace targets with guesses.
    if torch.rand((),device=views.device)<.65:
        strength=torch.rand((len(views),1,1,1,1),device=views.device)*.20+.05
        views=(views+torch.randn_like(views)*strength).clamp(-1,1)
    return mesh_loss(model(views),target)

def loss_for_variant(variant):
    if variant=='silhouette':return lambda model,batch:silhouette_loss(model,*batch)
    if variant=='robust_views':return lambda model,batch:robust_mesh_loss(model,*batch)
    if variant=='standard':return None
    raise ValueError('Unknown candidate variant')
