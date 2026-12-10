"""Native high-resolution procedural targets, NOT real vehicle scans."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation,binary_erosion
from cs_synthetic import geometry,render,FAMILIES,PALETTE
from photo.views9 import VIEWS9
from cs_models import mesh_loss

TRAIN_DESIGNS=2000
VAL_DESIGNS=32
GRID=128

def sample(folder,index,validation=False):
    limit=VAL_DESIGNS if validation else TRAIN_DESIGNS
    if not 0<=index<limit:raise ValueError('Invalid synthetic design index')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    seed=(900000 if validation else 100000)+index
    path=folder/f'{seed}.npz'
    try:
        with np.load(path,allow_pickle=False) as data:
            vox,views=data['occupancy'],data['views']
        if vox.shape!=(GRID,)*3 or vox.dtype!=np.bool_ or views.shape!=(9,128,128,4) or views.dtype!=np.uint8:raise ValueError('Invalid cache')
        if not vox.any() or vox.all():raise ValueError('Empty or solid geometry')
        return views,vox
    except (OSError,ValueError,KeyError):pass
    lab=geometry(FAMILIES[index%len(FAMILIES)],seed,grid_size=GRID,rich=True)
    vox=lab>0
    palette=PALETTE.copy();rng=np.random.default_rng(seed+3000000)
    palette[1]=rng.choice([[28,30,34],[190,193,196],[236,237,230],[45,65,112],[128,23,28],[76,78,82],[63,92,68],[165,135,90]])
    views=np.stack([np.asarray(render(lab,a,e,size=128,palette=palette)) for a,e in VIEWS9])
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:np.savez_compressed(f,occupancy=vox,views=views)
    temp.replace(path)
    return views,vox

def cached_designs(folder):
    return sorted(int(p.stem)-100000 for p in Path(folder).glob('*.npz') if p.stem.isdigit() and 100000<=int(p.stem)<100000+TRAIN_DESIGNS)

def inputs(views,device):
    a=views.astype(np.float32)/255
    a[:,:,:,:3]*=a[:,:,:,3:4]
    return (torch.from_numpy(a.transpose(0,3,1,2).copy())[None]*2-1).to(device)

def points(vox,seed,device,validation=False):
    rng=np.random.default_rng(seed)
    n=32768 if validation else 4096
    idx=rng.integers(0,GRID**3,size=n)
    if not validation:
        fg=np.flatnonzero(vox);edge=np.flatnonzero(binary_dilation(vox)^binary_erosion(vox))
        if len(fg):idx=np.concatenate((idx,rng.choice(fg,2048,replace=True)))
        if len(edge):idx=np.concatenate((idx,rng.choice(edge,2048,replace=True)))
    ijk=np.stack(np.unravel_index(idx,vox.shape),-1)
    xyz=torch.from_numpy(ijk.astype(np.float32)/(GRID-1)*2-1)[None].to(device)
    target=torch.from_numpy(vox.reshape(-1)[idx].astype(np.float32))[None].to(device)
    return xyz,target

def train_fine(model,opt,folder,index,device):
    views,vox=sample(folder,index%TRAIN_DESIGNS)
    x=inputs(views,device)
    xyz,truth=points(vox,100+index,device)
    # Native 128³ truth; the 32³ coarse branch is trained from it as well.
    target=F.interpolate(torch.from_numpy(vox.astype(np.float32))[None,None].to(device),size=(32,32,32),mode='area')[:,0]
    opt.zero_grad(set_to_none=True)
    latent=model.encode_volume(x);coarse=model.decoder(latent)[:,0]
    pred=model.query(latent,coarse,xyz)
    loss=mesh_loss(coarse,target)+F.binary_cross_entropy_with_logits(pred,truth)
    if not torch.isfinite(loss):raise ValueError('Nonfinite high-resolution geometry loss')
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    return float(loss.detach())

@torch.no_grad()
def validate_fine(model,folder,device):
    # Fixed disjoint designs and uniformly sampled 128-grid points.
    scores=[]
    for i in (0,7,14,21):
        views,vox=sample(folder,i,validation=True)
        xyz,truth=points(vox,8000+i,device,validation=True)
        pred=model.fine_forward(inputs(views,device),xyz)>0;truth=truth>.5
        scores.append(float((pred&truth).sum()/(pred|truth).sum().clamp_min(1)))
    return sum(scores)/len(scores)

def photo_exercise(folder,index,rng,device,unknown_refs=False):
    from photo.data_v5 import reference
    from cs_v4_models import pose_features
    from photo.views9 import cameras9
    views,vox=sample(folder,index)
    all_images=inputs(views,device)[0]
    targets=[rng.choice([0,4]),rng.choice([2,6]),rng.choice([1,3,5,7,8])]
    rng.shuffle(targets)
    others=[i for i in range(9) if i not in targets]
    refs=rng.sample(others,rng.choice([2,4]))
    images=torch.stack([reference(all_images[i]) for i in refs])[None]
    poses=torch.stack([pose_features(None,True) if unknown_refs else pose_features(VIEWS9[i]) for i in refs])[None].to(device)
    return images,poses,cameras9(device)[targets][None],all_images[targets],torch.from_numpy(vox.astype(np.float32))[None].to(device)
