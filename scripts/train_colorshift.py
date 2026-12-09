"""Train original models from random weights on local, rights-reviewed vehicle examples."""
import argparse,json,os,sys,random,traceback
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from cs_models import CSPhoto,CSReconstruction,photo_loss,mesh_loss,sample_photo,text_tokens,camera_features,IMAGE_SIZE,GRID_SIZE,VERSION,VIEWS
from cs_dataset import VehicleDataset,load_manifest,digest
from cs_synthetic import build
from incidents import record,flush,classify
from cs_training_dashboard import update as dashboard
ROOT=Path(__file__).resolve().parents[1]
def model_for(stage):return CSPhoto() if stage=='photo' else CSReconstruction()
def loss_for(model,stage,batch):
    return photo_loss(model,*batch) if stage=='photo' else mesh_loss(model(batch[0]),batch[1])
def epoch(model,loader,stage,device,optim=None,progress=None,candidate_loss=None):
    total=0.;n=0;model.train(optim is not None)
    with torch.set_grad_enabled(optim is not None):
        for i,batch in enumerate(loader,1):
            batch=[x.to(device) for x in batch]
            if optim:optim.zero_grad(set_to_none=True)
            loss=candidate_loss(model,batch) if candidate_loss is not None and optim is not None else loss_for(model,stage,batch)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            if optim:
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optim.step()
            total+=float(loss.detach())*len(batch[0]);n+=len(batch[0])
            if progress and (i==len(loader) or i%max(1,len(loader)//20)==0):
                print(f'{progress} | {i}/{len(loader)} ({100*i/len(loader):.0f}%)',flush=True)
                dashboard(stage=stage,batch=i,batches=len(loader))
    if not n:raise ValueError('Empty training split')
    return total/n
def atomic_torch(path,data):
    tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)
def train(manifest,epochs,batch,stage,device,seed,folder,resume=True):
    data=load_manifest(manifest);rows=data['samples'];ds_hash=digest(manifest)
    model=model_for(stage).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4)
    loaders={s:DataLoader(VehicleDataset(manifest,rows,s,stage),batch_size=batch,shuffle=s=='train',num_workers=0) for s in ('train','validation','test')}
    folder.mkdir(parents=True,exist_ok=True)
    resume_path=folder/(stage+'-resume.pt');best=float('inf');history=[];weights=None;start=0
    if resume and resume_path.is_file():
        c=torch.load(resume_path,map_location='cpu',weights_only=True)
        if c.get('architecture')!=VERSION or c.get('dataset_sha256')!=ds_hash or c.get('stage')!=stage or c.get('seed')!=seed:raise ValueError('Incompatible resume checkpoint')
        model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);history=c['history'];weights=c['best_weights'];best=c['best'];start=c['epoch']
        print(f'{stage} reprise apres epoch {start}',flush=True)
    for i in range(start,epochs):
        # Repeatable shuffling and noise schedule per epoch, including resumed runs.
        torch.manual_seed(seed+i);torch.cuda.manual_seed_all(seed+i)
        dashboard(phase='INITIAL_TRAINING',stage=stage,epoch=i+1,epochs=epochs,batch=0,batches=len(loaders['train']))
        tr=epoch(model,loaders['train'],stage,device,opt,progress=f'{stage} epoch {i+1}/{epochs}')
        torch.manual_seed(seed+100000);torch.cuda.manual_seed_all(seed+100000)
        va=epoch(model,loaders['validation'],stage,device)
        history.append({'epoch':i+1,'train_loss':tr,'validation_loss':va})
        print(f'{stage} {i+1}/{epochs} | train {tr:.6f} | validation {va:.6f}',flush=True)
        dashboard(train_loss=tr,validation_loss=va)
        if va<best:
            best=va;weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        atomic_torch(resume_path,dict(architecture=VERSION,stage=stage,dataset_sha256=ds_hash,seed=seed,epoch=i+1,model=model.state_dict(),optimizer=opt.state_dict(),history=history,best=best,best_weights=weights))
    if weights is None:raise ValueError('No learned weights')
    model.load_state_dict(weights);torch.manual_seed(seed+200000);torch.cuda.manual_seed_all(seed+200000)
    test=epoch(model,loaders['test'],stage,device)
    checkpoint={'architecture':VERSION,'stage':stage,'origin':'COLORSHIFT_RANDOM_INIT','dataset_sha256':ds_hash,'dataset_origin':data.get('origin','REVIEWED_CUSTOM'),'train_names':sorted({r['name'].strip().casefold() for r in rows if r['split']=='train'}),'state_dict':weights,'history':history,'test_loss':test,'seed':seed,'qualified':False}
    atomic_torch(folder/(stage+'.pt'),checkpoint)
    print(f'{stage} poids locaux sauvegardes. Non qualifies pour publication.',flush=True)
    return {'epochs':len(history),'validation_loss':best,'test_loss':test}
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
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,default=None);p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch',type=int,default=2);p.add_argument('--seed',type=int,default=42);p.add_argument('--stage',choices=['all','photo','mesh'],default='all');p.add_argument('--smoke',action='store_true');p.add_argument('--fresh',action='store_true');p.add_argument('--synthetic-count',type=int,default=60);p.add_argument('--synthetic',action='store_true');a=p.parse_args()
    if a.smoke:smoke();return 0
    if a.epochs<1 or a.batch<1:raise ValueError('Invalid training settings')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    print('GPU:',torch.cuda.get_device_name(0),flush=True)
    torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    real=ROOT/'source/training/dataset.json'
    manifest=a.manifest.resolve() if a.manifest else (real if real.is_file() and not a.synthetic else build(ROOT/f'source/training/synthetic-v1-{a.synthetic_count}',a.synthetic_count))
    data=load_manifest(manifest)
    if data.get('origin')=='COLORSHIFT_SYNTHETIC':print('APPRENTISSAGE SYNTHETIQUE : aucune identite reelle apprise.',flush=True)
    else:print('APPRENTISSAGE CORPUS LOCAL : droits et identites sous responsabilite du verificateur.',flush=True)
    ds_hash=digest(manifest)
    folder=ROOT/'local'/'cs-weights'/(ds_hash[:16]+f'-seed-{a.seed}'+('-fresh-'+__import__('uuid').uuid4().hex[:8] if a.fresh else ''))
    report={'dataset_origin':data.get('origin','REVIEWED_CUSTOM'),'samples':len(data['samples']),'dataset_sha256':ds_hash,'qualified':False,'models':{}}
    for stage in (('photo','mesh') if a.stage=='all' else (a.stage,)):
        report['models'][stage]=train(manifest,a.epochs,a.batch,stage,'cuda',a.seed,folder,not a.fresh)
        torch.cuda.empty_cache()
    if all((folder/(s+'.pt')).is_file() for s in ('photo','mesh')):
        # Activate only a complete pair. Keep previous weights until both complete.
        target=ROOT/'local'/'cs-weights'/'active.json'
        tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps({'folder':folder.name,'dataset_sha256':ds_hash}),encoding='utf-8');tmp.replace(target)
    (folder/'training-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Entrainement termine. Rapport local : '+str(folder/'training-report.json'),flush=True)
    if data.get('origin')=='COLORSHIFT_SYNTHETIC':
        name=next(r['name'] for r in data['samples'] if r['split']=='train')
        print('Nom de test appris (fictif) : '+name,flush=True)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:
        traceback.print_exc();record('worker',classify(e));flush();raise
