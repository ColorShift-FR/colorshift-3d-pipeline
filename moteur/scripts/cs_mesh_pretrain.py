"""Independent calibrated geometry practice, never a production checkpoint."""
import torch
import numpy as np
from cs_models import VIEWS,mesh_loss
from photo.views9 import VIEWS9
from cs_dataset import image_tensor,safe_path
from model3d.network import MeshV3
from cs_v4_train import clone
from cs_optim_state import pack_optim,restore_optim
from train_colorshift import atomic_torch

def calibrated_sample(root,row,device):
    views=torch.stack([image_tensor(safe_path(root,row['images'][VIEWS.index(v)])) for v in VIEWS9])[None].to(device)
    vox=np.load(safe_path(root,row['occupancy']),allow_pickle=False)
    if vox.shape!=(32,32,32) or not np.isin(vox,[0,1]).all() or not 0<vox.sum()<vox.size:
        raise ValueError('Invalid calibrated occupancy')
    return views,torch.from_numpy(vox.astype(np.float32))[None].to(device)

def practice(manifest,prior,folder,ds,device,cycle,version,budget=8,progress=None,expert=False):
    """Bounded training on true paired synthetic images/occupancy only.
    Keep a separate checkpoint; do not make a release or publish a GLB.
    """
    train=prior['train'];val=prior['validation']
    if not train or not val or budget<1:raise ValueError('Empty calibrated split or invalid budget')
    path=folder/'mesh9-calibrated.pt'
    model=MeshV3(view_count=9,expert=expert).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    seen=0
    if path.is_file():
        c=torch.load(path,map_location='cpu',weights_only=True)
        if c.get('dataset')!=ds or c.get('version')!=version or c.get('stage')!='mesh_calibrated':
            raise ValueError('Incompatible calibrated checkpoint')
        model.load_compatible(c['weights'])
        restore_optim(model,opt,c.get('optimizer'))
        seen=int(c.get('steps',0));del c
    else:
        # Seed the independent practice from existing compatible 3D weights.
        for name in ('mesh9-working.pt','mesh9.pt'):
            p=folder/name
            if not p.is_file():continue
            c=torch.load(p,map_location='cpu',weights_only=True)
            if c.get('dataset')==ds and c.get('version')==version and c.get('stage')=='mesh':
                model.load_compatible(c['weights'])
                del c
                break
            del c
    model.train()
    count=min(budget,len(train))
    for k in range(count):
        row=train[(seen+k)%len(train)]
        views,vox=calibrated_sample(manifest.parent,row,device)
        opt.zero_grad(set_to_none=True)
        loss=mesh_loss(model(views),vox)
        if not torch.isfinite(loss):raise ValueError('Nonfinite calibrated 3D loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if progress:progress(k+1,count)
    model.eval();scores=[]
    with torch.no_grad():
        for row in val:
            views,vox=calibrated_sample(manifest.parent,row,device)
            pred=model(views)>0;truth=vox>.5
            scores.append(float((pred&truth).sum()/(pred|truth).sum().clamp_min(1)))
    iou=sum(scores)/len(scores)
    info=dict(version=version,dataset=ds,stage='mesh_calibrated',origin='COLORSHIFT_RANDOM_INIT',weights=clone(model),
              optimizer=pack_optim(model,opt),cycle=cycle,steps=seen+count,validation_iou=iou)
    atomic_torch(path,info)
    return dict(steps=seen+count,validation_iou=iou,validation_count=len(scores),cycle=cycle,parameters=sum(p.numel() for p in model.parameters()))
