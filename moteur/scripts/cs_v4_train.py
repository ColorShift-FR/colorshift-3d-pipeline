"""V4 paired real geometry first, multi-reference Photo second, 20-view mesh adaptation third."""
import argparse,json,random,shutil,uuid
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from torch.utils.data import Dataset,DataLoader
from cs_dataset import load_manifest,safe_path,digest,image_tensor
from cs_models import mesh_loss
from cs_v4_models import VERSION,SIZE,INDICES,PhotoV4,MeshV3,cameras,all_views,photo_loss,PRIMARY,pose_features,MAX_REFS
from cs_models import VIEWS
from cs_training_dashboard import update as dashboard
from train_colorshift import atomic_torch
from cs_v3_catalog import MANIFEST,build
ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'local'/'v4-weights'
def ref_tensor(path):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGBA')
        bg=Image.new('RGBA',im.size,(127,127,127,255));bg.alpha_composite(im)
        im=ImageOps.pad(bg.convert('RGB'),(SIZE,SIZE),method=Image.Resampling.LANCZOS,color=(127,127,127))
        return torch.from_numpy(np.array(im,dtype=np.float32).transpose(2,0,1).copy()/127.5-1)
def as_reference(t,augment=False):
    a=(t[:,3:4]+1)/2;rgb=(t[:,:3]+1)/2
    bg=torch.rand((len(t),3,1,1))*.6+.2 if augment else torch.full((len(t),3,1,1),.5)
    return (rgb+(1-a)*bg)*2-1
class Vehicles(Dataset):
    def __init__(self,manifest,rows,split):
        self.root=manifest.parent;self.rows=[r for r in rows if r['split']==split];self.training=split=='train'
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        images=torch.stack([image_tensor(safe_path(self.root,p)) for p in r['images']])
        count=random.choice([2,4]) if self.training else 4
        idx=[VIEWS.index(v) for v in PRIMARY[:count]]
        # Both known camera labels and unknown capture poses are trained.
        # Anonymous scan headings are provisional, not verified front labels.
        refs=as_reference(images[idx],self.training)
        poses=[pose_features(PRIMARY[j] if r.get('heading_verified') is not False else None) for j in range(count)]
        captures=r.get('reference_images',[])
        if captures and (not self.training or random.random()<.65):
            n=min(count,len(captures))
            picks=random.sample(captures,n) if self.training else [captures[min(len(captures)-1,int(j*len(captures)/n))] for j in range(n)]
            refs=torch.stack([ref_tensor(safe_path(self.root,p)) for p in picks])
            poses=[pose_features(None) for _ in picks]
        if self.training and r.get('external_references') and random.random()<.65:
            # External inputs are attached to a verified named TRAIN sample only.
            items=r['external_references'][:MAX_REFS-len(refs)]
            paths=[safe_path(self.root,x['path']) for x in items]
            refs=torch.cat([refs,torch.stack([ref_tensor(p) for p in paths])],0)
            poses += [pose_features(None,False) for _ in paths]
        elif self.training and random.random()<.55:
            # Supplementary references in training come from the same paired
            # sample, never unrelated photographs promoted to ground truth.
            extra=random.sample(range(24),random.randint(1,MAX_REFS-len(refs)))
            refs=torch.cat([refs,as_reference(images[extra],True)],0)
            poses+= [pose_features(None,False) for _ in extra]
        vox=np.load(safe_path(self.root,r['occupancy']),allow_pickle=False)
        if vox.shape!=(32,32,32) or not np.isin(vox,[0,1]).all() or not 0<vox.sum()<vox.size:raise ValueError('Invalid occupancy')
        return refs,torch.stack(poses),images[INDICES],torch.from_numpy(vox.astype(np.float32))
def clone(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def iou(a,b):
    a=a>.5;b=b>.5
    return float((a&b).sum()/((a|b).sum().clamp_min(1)))
def score(model,loader,stage,device,photo=None,optim=None):
    model.train(optim is not None);losses=[];metrics=[]
    if photo is not None:photo.eval()
    for i,(refs,refposes,views,vox) in enumerate(loader,1):
        refs,refposes,views,vox=[v.to(device) for v in (refs,refposes,views,vox)]
        if optim:optim.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optim is not None):
            if stage=='photo':
                if optim:
                    idx=torch.randperm(20,device=device)[:2]
                    pred=model(refs,cameras(device)[idx][None].expand(len(refs),-1,-1),refposes);target=views[:,idx]
                else:pred=all_views(model,refs,refposes);target=views
                loss=photo_loss(pred,target);metric=iou((pred[:,:,3]+1)/2,(target[:,:,3]+1)/2)
            else:
                x=all_views(photo,refs,refposes) if photo is not None and (not optim or i%2==0) else views
                pred=model(x);loss=mesh_loss(pred,vox);metric=iou(pred.sigmoid(),vox)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            if optim:loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step()
        losses.append(float(loss.detach()));metrics.append(metric)
        if i==len(loader) or i%max(1,len(loader)//20)==0:
            print(f'{stage} | {i}/{len(loader)} | {100*i/len(loader):.0f} %',flush=True)
            dashboard(batch=i,batches=len(loader))
    if not losses:raise ValueError('Empty split')
    return sum(losses)/len(losses),100*sum(metrics)/len(metrics)
def train_stage(stage,model,loaders,folder,device,epochs,ds_hash,photo=None,initial=None,on_epoch=None):
    target=folder/(stage+'.pt');history=[];best=float('inf');weights=None;start=0
    if target.is_file():
        c=torch.load(target,map_location='cpu',weights_only=True)
        if c.get('version')!=VERSION or c.get('dataset')!=ds_hash or c.get('stage')!=stage:raise ValueError('Incompatible checkpoint')
        model.load_state_dict(c['weights']);best=c['best'];weights=c['weights'];history=c['history'];start=len(history)
    elif initial is not None:model.load_state_dict(initial)
    model.to(device);opt=torch.optim.AdamW(model.parameters(),lr=2e-4 if stage!='mesh-adapt' else 5e-5)
    for e in range(start,start+epochs):
        if shutil.disk_usage(folder).free<2*1024**3:raise OSError('DISK_LOW')
        random.seed(42+e);torch.manual_seed(42+e)
        dashboard(phase='TRAINING',stage='photo' if stage=='photo' else 'mesh',epoch=e+1,epochs=start+epochs,batch=0,batches=len(loaders['train']))
        tr,_=score(model,loaders['train'],stage,device,photo,opt)
        dashboard(phase='VALIDATION',batch=0,batches=len(loaders['validation']))
        va,metric=score(model,loaders['validation'],stage,device,photo)
        history.append(dict(epoch=e+1,train_loss=tr,validation_loss=va,metric=metric))
        if va<best:best=va;weights=clone(model)
        atomic_torch(target,dict(version=VERSION,dataset=ds_hash,stage=stage,origin='COLORSHIFT_RANDOM_INIT',weights=weights,best=best,history=history))
        dashboard(train_loss=tr,validation_loss=va)
        if on_epoch is not None:on_epoch(model,e+1)
        print(f'{stage} epoch {e+1} | loss {tr:.5f} | validation {va:.5f} | IoU {metric:.2f}%',flush=True)
    model.load_state_dict(weights);model.eval()
    return model
def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=20);p.add_argument('--adapt-epochs',type=int,default=5);a=p.parse_args()
    if a.epochs<1 or a.adapt_epochs<1:raise ValueError('Positive epochs required')
    build()
    if not MANIFEST.is_file():
        print('V4 attend des vehicules 3D reels prepares. Lancer outils/AJOUTER_DONNEES.bat. Aucun retour au corpus synthetique.',flush=True);return 2
    try:data=load_manifest(MANIFEST)
    except ValueError as e:
        print('Corpus non pret : '+str(e),flush=True);return 2
    if data.get('origin')!='COLORSHIFT_REVIEWED_REAL':print('Corpus reel verifie requis.',flush=True);return 2
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    ds_hash=digest(MANIFEST);folder=WEIGHTS/ds_hash[:16];folder.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(folder).free<2*1024**3:raise OSError('DISK_LOW')
    rows=data['samples']
    anonymous=sum(r.get('identity_verified') is False for r in rows)
    if anonymous:print(f'ATTENTION : {anonymous} scans anonymes, orientation provisoire ; test separe par scan, pas par modele garanti.',flush=True)
    loaders={s:DataLoader(Vehicles(MANIFEST,rows,s),batch_size=1,shuffle=s=='train',num_workers=0) for s in ('train','validation','test')}
    dashboard(dataset='COLORSHIFT_REVIEWED_REAL',focus='both',photo_architecture='MULTI_REFERENCE_128',samples=len(rows))
    torch.manual_seed(42)
    mesh=train_stage('mesh',MeshV3(),loaders,folder,'cuda',a.epochs,ds_hash)
    initial=clone(mesh);del mesh;torch.cuda.empty_cache()
    photo=train_stage('photo',PhotoV4(),loaders,folder,'cuda',a.epochs,ds_hash)
    run=folder/('pair-'+uuid.uuid4().hex[:12]);run.mkdir()
    mesh=train_stage('mesh-adapt',MeshV3(),loaders,run,'cuda',a.adapt_epochs,ds_hash,photo,initial)
    dashboard(phase='TEST',stage='both')
    _,pmetric=score(photo,loaders['test'],'photo','cuda')
    _,gmetric=score(mesh,loaders['test'],'mesh-adapt','cuda',photo)
    _,rmetric=score(mesh,loaders['test'],'mesh','cuda')
    atomic_torch(run/'photo.pt',dict(version=VERSION,dataset=ds_hash,stage='photo',origin='COLORSHIFT_RANDOM_INIT',weights=clone(photo)))
    atomic_torch(run/'mesh.pt',dict(version=VERSION,dataset=ds_hash,stage='mesh',origin='COLORSHIFT_RANDOM_INIT',weights=clone(mesh)))
    report=dict(version=VERSION,dataset=ds_hash,photo_mask_iou=pmetric,mesh_generated_iou=gmetric,mesh_reference_iou=rmetric,qualified=False)
    (run/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    tmp=WEIGHTS/'active.tmp';tmp.write_text(json.dumps({'folder':str(run.relative_to(WEIGHTS)),'dataset':ds_hash}),encoding='utf-8');tmp.replace(WEIGHTS/'active.json')
    dashboard(force=True,status='COMPLETE',phase='FINISHED',test_scores={'photo':pmetric,'mesh_generated':gmetric,'mesh_reference':rmetric})
    print('V4 pair local disponible, non qualifie. '+str(run),flush=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
