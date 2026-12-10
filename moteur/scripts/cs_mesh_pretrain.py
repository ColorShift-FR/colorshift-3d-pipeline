"""Independent calibrated geometry practice, never a production checkpoint."""
from pathlib import Path
import torch
import numpy as np
from cs_models import VIEWS,mesh_loss
from photo.views9 import VIEWS9
from cs_dataset import image_tensor,safe_path
from model3d.network import MeshV3
from cs_v4_train import clone
from cs_optim_state import pack_optim,restore_optim
from train_colorshift import atomic_torch
from cs_turbo import AdaptiveBatch,Prefetch,env_int,move,loader_settings
import time

def calibrated_sample(root,row,device):
    views=torch.stack([image_tensor(safe_path(root,row['images'][VIEWS.index(v)])) for v in VIEWS9])[None].to(device)
    vox=np.load(safe_path(root,row['occupancy']),allow_pickle=False)
    if vox.shape!=(32,32,32) or not np.isin(vox,[0,1]).all() or not 0<vox.sum()<vox.size:
        raise ValueError('Invalid calibrated occupancy')
    return views,torch.from_numpy(vox.astype(np.float32))[None].to(device)

def practice(manifest,prior,folder,ds,device,cycle,version,budget=8,progress=None,expert=False,teacher_rows=()):
    """Bounded training on true paired synthetic images/occupancy only.
    Keep a separate checkpoint; do not make a release or publish a GLB.
    """
    train=prior['train'];val=prior['validation']
    if not train or not val or budget<1:raise ValueError('Empty calibrated split or invalid budget')
    path=folder/'mesh9-calibrated.pt'
    model=MeshV3(view_count=9,expert=expert).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    seen=0;fine_steps=0;teacher_steps=0;fine_iou=None;fine_validation_step=0;batch_hint=2;batch_successes=0
    if path.is_file():
        c=torch.load(path,map_location='cpu',weights_only=True)
        if c.get('dataset')!=ds or c.get('version')!=version or c.get('stage')!='mesh_calibrated':
            raise ValueError('Incompatible calibrated checkpoint')
        model.load_compatible(c['weights'])
        restore_optim(model,opt,c.get('optimizer'),allow_expansion=True)
        seen=int(c.get('steps',0));fine_steps=int(c.get('fine_steps',0));teacher_steps=int(c.get('teacher_steps',0))
        fine_iou=c.get('fine_iou');fine_validation_step=int(c.get('fine_validation_step',0));batch_hint=int(c.get('turbo_batch_hint',2));batch_successes=int(c.get('turbo_batch_successes',0));del c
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
    turbo=AdaptiveBatch(device,max_batch=env_int('COLORSHIFT_MESH_BATCH',8,1,8),start=batch_hint)
    turbo.successes=max(0,min(3,batch_successes))
    workers,depth=loader_settings();depth=min(8,depth*2)
    tasks=[train[(seen+k)%len(train)] for k in range(count)]
    start=time.perf_counter();done=0
    def backward(part):
        views=move(torch.cat([x[0] for x in part]),device)
        vox=move(torch.cat([x[1] for x in part]),device)
        pred=model(views)
        # Keep each car's own foreground weighting and overlap loss.
        losses=[mesh_loss(p[None],t[None]) for p,t in zip(pred,vox)]
        loss=torch.stack(losses).mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite calibrated 3D loss')
        loss.backward()
        return [float(v.detach()) for v in losses]
    with Prefetch(tasks,lambda row:calibrated_sample(manifest.parent,row,'cpu'),workers=workers,depth=depth) as loader:
        while done<count:
            n=min(turbo.limit(),depth,count-done)
            turbo.run(loader.take(n),opt,backward,model.parameters());done+=n
            if progress:progress(done,count)
    if torch.device(device).type=='cuda':torch.cuda.synchronize()
    mesh_seconds=max(.001,time.perf_counter()-start)
    opt.zero_grad(set_to_none=True)
    if expert:
        from cs_mesh_curriculum import train_fine,validate_fine
        from cs_teacher_cache import read_targets,target_path
        from photo.data_v5 import rgba
        native=folder/'mesh-rich-v1'
        train_fine(model,opt,native,fine_steps,device);fine_steps+=1
        available=[r for r in teacher_rows if r.get('split')=='train' and target_path(r) is not None and target_path(r).is_file()]
        if available:
            row=available[teacher_steps%len(available)];target=read_targets(row)
            if target is not None:
                image=rgba(Path(row['target']),256)[None].to(device)
                features,depth=(v[None].to(device) for v in target)
                opt.zero_grad(set_to_none=True)
                teach=model.teacher_loss(image,features,depth,(image[:,3:4]+1)/2)
                if torch.isfinite(teach):
                    (.3*teach).backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();teacher_steps+=1
        if fine_iou is None or fine_steps%4==0:
            model.eval();fine_iou=validate_fine(model,native,device);fine_validation_step=fine_steps
    model.eval();scores=[]
    with torch.no_grad():
        for row in val:
            views,vox=calibrated_sample(manifest.parent,row,device)
            pred=model(views)>0;truth=vox>.5
            scores.append(float((pred&truth).sum()/(pred|truth).sum().clamp_min(1)))
    iou=sum(scores)/len(scores)
    info=dict(version=version,dataset=ds,stage='mesh_calibrated',origin='COLORSHIFT_RANDOM_INIT',weights=clone(model),
              optimizer=pack_optim(model,opt),cycle=cycle,steps=seen+count,validation_iou=iou,
              fine_steps=fine_steps,teacher_steps=teacher_steps,fine_iou=fine_iou,fine_validation_step=fine_validation_step,
              turbo_batch_hint=turbo.size,turbo_batch_successes=turbo.successes)
    atomic_torch(path,info)
    return dict(steps=seen+count,validation_iou=iou,validation_count=len(scores),cycle=cycle,parameters=sum(p.numel() for p in model.parameters()),
                fine_steps=fine_steps,teacher_steps=teacher_steps,fine_iou=fine_iou,fine_validation_step=fine_validation_step,
                turbo_batch=turbo.max_used,turbo_updates=turbo.updates,turbo_retries=turbo.oom_retries,turbo_seconds=mesh_seconds,turbo_examples_hour=count*3600/mesh_seconds)
