"""Train original models from random weights on local, rights-reviewed vehicle examples."""
import argparse,json,os,sys,random,traceback
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from cs_models import CSPhoto,CSReconstruction,photo_loss,mesh_loss,sample_photo,text_tokens,camera_features,IMAGE_SIZE,GRID_SIZE,VERSION,VIEWS
from cs_dataset import VehicleDataset,load_manifest,digest
from incidents import record,flush,classify
ROOT=Path(__file__).resolve().parents[1]
def model_for(stage):return CSPhoto() if stage=='photo' else CSReconstruction()
def loss_for(model,stage,batch):
    return photo_loss(model,*batch) if stage=='photo' else mesh_loss(model(batch[0]),batch[1])
def epoch(model,loader,stage,device,optim=None):
    total=0.;n=0;model.train(optim is not None)
    with torch.set_grad_enabled(optim is not None):
        for batch in loader:
            batch=[x.to(device) for x in batch]
            if optim:optim.zero_grad(set_to_none=True)
            loss=loss_for(model,stage,batch)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            if optim:
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optim.step()
            total+=float(loss.detach())*len(batch[0]);n+=len(batch[0])
    if not n:raise ValueError('Empty training split')
    return total/n
def train(manifest,epochs,batch,stage,device,seed):
    data=load_manifest(manifest);rows=data['samples']
    model=model_for(stage).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4)
    loaders={s:DataLoader(VehicleDataset(manifest,rows,s,stage),batch_size=batch,shuffle=s=='train',num_workers=0) for s in ('train','validation','test')}
    best=float('inf');history=[];weights=None
    for i in range(epochs):
        tr=epoch(model,loaders['train'],stage,device,opt)
        va=epoch(model,loaders['validation'],stage,device)
        history.append({'epoch':i+1,'train_loss':tr,'validation_loss':va})
        print(f'{stage} {i+1}/{epochs} | train {tr:.6f} | validation {va:.6f}',flush=True)
        if va<best:
            best=va;weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights);test=epoch(model,loaders['test'],stage,device)
    folder=ROOT/'local'/'cs-weights';folder.mkdir(parents=True,exist_ok=True)
    checkpoint={'architecture':VERSION,'stage':stage,'origin':'COLORSHIFT_RANDOM_INIT','dataset_sha256':digest(manifest),'train_names':sorted({r['name'].strip().casefold() for r in rows if r['split']=='train'}),'state_dict':weights,'history':history,'test_loss':test,'seed':seed,'qualified':False}
    tmp=folder/(stage+'.tmp');torch.save(checkpoint,tmp);tmp.replace(folder/(stage+'.pt'))
    print(f'{stage} poids locaux sauvegardes. Non qualifies pour publication.',flush=True)
def smoke():
    # Synthetic tensors only, no vehicle data, no production checkpoint.
    torch.set_num_threads(2);torch.manual_seed(7)
    for stage in ('photo','mesh'):
        model=model_for(stage);opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
        if stage=='photo':
            batch=[torch.rand(1,4,IMAGE_SIZE,IMAGE_SIZE)*2-1,text_tokens('synthetic shape')[None],camera_features(0,0)[None]]
        else:
            vox=torch.zeros(1,GRID_SIZE,GRID_SIZE,GRID_SIZE);vox[:,8:24,8:24,8:24]=1
            batch=[torch.rand(1,4,4,IMAGE_SIZE,IMAGE_SIZE)*2-1,vox]
        before=next(model.parameters()).detach().clone()
        loss=loss_for(model,stage,batch);loss.backward();opt.step()
        assert torch.isfinite(loss) and not torch.equal(before,next(model.parameters()))
        if stage=='photo':
            im=sample_photo(model,batch[1],batch[2],seed=9,steps=2)
            assert im.shape==(1,4,IMAGE_SIZE,IMAGE_SIZE) and torch.isfinite(im).all()
        else:assert model(batch[0]).shape==vox.shape
        print(stage,'forward/backward OK',flush=True)
    print('Synthetic smoke only, no trained weights saved.',flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,default=ROOT/'source/training/dataset.json');p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch',type=int,default=2);p.add_argument('--seed',type=int,default=42);p.add_argument('--stage',choices=['all','photo','mesh'],default='all');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.smoke:smoke();return 0
    if not a.manifest.is_file():
        print('TRAINING_DATA_REQUIRED : source/training/dataset.json absent. Aucun poids tiers ni poids aleatoire deguise en IA entrainee.',flush=True)
        return 2
    if a.epochs<1 or a.batch<1:raise ValueError('Invalid training settings')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    for stage in (('photo','mesh') if a.stage=='all' else (a.stage,)):
        train(a.manifest.resolve(),a.epochs,a.batch,stage,'cuda',a.seed)
        torch.cuda.empty_cache()
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:
        traceback.print_exc();record('worker',classify(e));flush();raise
