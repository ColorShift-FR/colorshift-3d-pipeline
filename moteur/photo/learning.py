"""Weak visible-view objective for Photo V4."""
import torch
from cs_v4_models import cameras,all_views,pose_features,photo_loss
from shared.weak import canonical
def photo_match(model,refs,target):
    """Select the closest estimated target pose without declaring it the real camera."""
    refposes=torch.stack([pose_features(None,i==0) for i in range(refs.shape[1])])[None].to(refs.device)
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

