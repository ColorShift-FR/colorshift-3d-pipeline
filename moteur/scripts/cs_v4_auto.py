"""V4 autonomous training without 3DRealCar.
Real photos provide weak visible-view/shape supervision; original procedural
examples provide calibrated multi-view and occupancy supervision. Neither
learned nor inferred hidden geometry is labelled as real ground truth.
"""
import argparse,json,math,random,shutil,time,uuid
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from cs_random_references import AUTO,collect_round,read_state,valid_records,model_group
from cs_synthetic import build as build_prior
from cs_dataset import load_manifest,digest,image_tensor
from cs_reference_download import save
from cs_v4_models import VERSION,PhotoV4,MeshV3,MAX_REFS,pose_features
from cs_v4_train import Vehicles,score,train_stage,clone,ref_tensor
from cs_v4_weak import weak_photo_loss,weak_mesh_loss
from train_colorshift import atomic_torch
from cs_training_dashboard import update as dashboard
from cs_training_preview import init_preview,publish_preview

WEIGHTS=AUTO.parent/'v4-auto-weights'
PRIOR_ROOT=AUTO/'prior-60'
PRIOR_MANIFEST=PRIOR_ROOT/'dataset.json'
MODE='AUTO_WEAK_PHOTO_SYNTHETIC_PRIOR'
MIN_FREE=5*1024**3

def diverse(rows,split,limit,seed=None):
    """One random photograph per catalogue model; deterministic held-outs."""
    groups={}
    for r in rows:
        if r['split']==split:groups.setdefault(model_group(r['group']),[]).append(r)
    keys=list(groups)
    rng=random.Random(seed) if seed is not None else None
    if rng:rng.shuffle(keys)
    return [(rng.choice(groups[k]) if rng else groups[k][0]) for k in keys[:limit]]

def reference_set(row,rows):
    # Same catalogue generation only; individual cars/trim can differ.
    # Anchor remains primary, other images are weak supplemental references.
    selected=[row];seen={row.get('sha256',row['path'])}
    for r in rows:
        h=r.get('sha256',r['path'])
        if r['group']==row['group'] and r['split']==row['split'] and h not in seen:
            selected.append(r);seen.add(h)
            if len(selected)==MAX_REFS:break
    return selected

def reference_path(row):
    # When a person is detected outside the vehicle crop, only the cutout
    # is supplied to the model and gallery, never the uncropped background.
    return Path(row['target'] if row.get('use_masked_reference') else row['path'])

def real_input(row,device,rows=None):
    selected=reference_set(row,rows or [row])
    refs=torch.stack([ref_tensor(reference_path(r)) for r in selected])[None].to(device)
    target=image_tensor(Path(row['target'])).to(device)
    return refs,target

def show_preview(photo,mesh,rows,loader,device,status,anchor=None):
    """Show actual inputs and outputs; never block training on the UI."""
    try:
        if anchor is None:anchor=next((r for r in rows if r['split']=='train'),None)
        if anchor is not None:
            selected=reference_set(anchor,rows)
            refs=torch.stack([ref_tensor(reference_path(r)) for r in selected])[None].to(device)
            poses=torch.stack([pose_features(None,i==0) for i in range(len(selected))])[None].to(device)
            publish_preview(photo,mesh,refs,poses,anchor['group'],status+' — références catalogue, identité non vérifiée.',selected)
        else:
            refs,poses,_,_=loader.dataset[0]
            publish_preview(photo,mesh,refs[None].to(device),poses[None].to(device),'Véhicule procédural fictif',status+' — exercice synthétique de validation, aucune référence réelle disponible.')
    except Exception as e:
        print('Apercu local non actualise : '+type(e).__name__,flush=True)
        if torch.cuda.is_available():torch.cuda.empty_cache()

def synthetic_metrics(photo,mesh,loader,device):
    _,p=score(photo,loader,'photo',device)
    _,r=score(mesh,loader,'mesh',device)
    _,g=score(mesh,loader,'mesh-adapt',device,photo)
    return {'photo':p,'mesh_reference':r,'mesh_generated':g}

@torch.no_grad()
def real_metrics(photo,mesh,rows,device,library=None):
    if not rows:return None
    photo.eval();mesh.eval();p=[];m=[]
    for row in rows:
        refs,target=real_input(row,device,library)
        p.append(float(weak_photo_loss(photo,refs,target)))
        m.append(float(weak_mesh_loss(mesh,photo,refs,target)))
    result={'photo_visible_loss':sum(p)/len(p),'mesh_silhouette_loss':sum(m)/len(m)}
    if not all(math.isfinite(v) for v in result.values()):raise ValueError('Nonfinite weak validation loss')
    return result

def accepted(old,new,old_real,new_real):
    """Do not improve visible-view fit by sacrificing the calibrated prior."""
    if old_real is None or new_real is None:return False
    if any(not math.isfinite(float(v)) for d in (old,new,old_real,new_real) for v in d.values()):return False
    if any(new[k]<old[k]-2.0 for k in ('photo','mesh_reference','mesh_generated')):return False
    if any(new_real[k]>old_real[k]*1.03+.003 for k in old_real):return False
    return sum(new_real.values())<=sum(old_real.values())-.001

def fit_real(photo,mesh,rows,device,library=None):
    photo_opt=torch.optim.AdamW(photo.parameters(),lr=2e-5)
    mesh_opt=torch.optim.AdamW(mesh.parameters(),lr=2e-5)
    photo.train();mesh.train()
    for i,row in enumerate(rows,1):
        refs,target=real_input(row,device,library)
        dashboard(phase='OBSERVATION',stage='photo',batch=i,batches=len(rows))
        photo_opt.zero_grad(set_to_none=True)
        loss=weak_photo_loss(photo,refs,target)
        if not torch.isfinite(loss):raise ValueError('Nonfinite weak photo loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(photo.parameters(),1.);photo_opt.step()
        dashboard(phase='OBSERVATION',stage='mesh',batch=i,batches=len(rows))
        mesh_opt.zero_grad(set_to_none=True)
        loss3d=weak_mesh_loss(mesh,photo,refs,target)
        if not torch.isfinite(loss3d):raise ValueError('Nonfinite weak mesh loss')
        loss3d.backward();torch.nn.utils.clip_grad_norm_(mesh.parameters(),1.);mesh_opt.step()
        print(f'Photos reelles {i}/{len(rows)} | Photo visible {float(loss.detach()):.4f} | 3D silhouette {float(loss3d.detach()):.4f}',flush=True)

def read_checkpoint(path,stage,ds):
    c=torch.load(path,map_location='cpu',weights_only=True)
    if c.get('version')!=VERSION or c.get('dataset')!=ds or c.get('stage')!=stage or c.get('origin')!='COLORSHIFT_RANDOM_INIT':raise ValueError('Incompatible automatic checkpoint')
    return c

def load_active(ds,device):
    path=WEIGHTS/'active.json'
    if not path.is_file():return None
    a=json.loads(path.read_text(encoding='utf-8'))
    folder=(WEIGHTS/a['folder']).resolve()
    if not folder.is_relative_to(WEIGHTS.resolve()) or a.get('dataset')!=ds or a.get('training_mode')!=MODE:raise ValueError('Invalid automatic checkpoint pointer')
    photo=PhotoV4();mesh=MeshV3()
    photo.load_state_dict(read_checkpoint(folder/'photo.pt','photo',ds)['weights'])
    mesh.load_state_dict(read_checkpoint(folder/'mesh.pt','mesh',ds)['weights'])
    return photo.to(device),mesh.to(device),a

def publish(photo,mesh,ds,cycle,weak_cycles,metrics,real,counts):
    if shutil.disk_usage(WEIGHTS).free<MIN_FREE:raise OSError('DISK_LOW')
    folder=WEIGHTS/('pair-'+uuid.uuid4().hex[:12]);folder.mkdir()
    for stage,model in [('photo',photo),('mesh',mesh)]:
        atomic_torch(folder/(stage+'.pt'),dict(version=VERSION,dataset=ds,stage=stage,origin='COLORSHIFT_RANDOM_INIT',weights=clone(model),training_mode=MODE))
    info=dict(folder=folder.name,dataset=ds,training_mode=MODE,cycle=cycle,weak_cycles=weak_cycles,reference_counts=counts,qualified=False)
    save(folder/'report.json',{**info,'synthetic_validation_iou':metrics,'real_weak_validation_loss':real,'metric_notice':'Real losses are visible-view proxies, not true 3D or unseen-view accuracy.'})
    save(WEIGHTS/'active.json',info)
    return info

def bootstrap(loaders,ds,device,epochs,rows):
    folder=WEIGHTS/'bootstrap';folder.mkdir(exist_ok=True)
    def stage(name,model,n,photo=None,initial=None,on_epoch=None):
        target=folder/(name+'.pt')
        done=0
        if target.is_file():
            c=read_checkpoint(target,name,ds)
            done=len(c.get('history',[]))
            if done>=n:
                model.load_state_dict(c['weights']);return model.eval().to(device)
        return train_stage(name,model,loaders,folder,device,n-done,ds,photo,initial,on_epoch)
    dashboard(phase='INITIAL_TRAINING',stage='mesh')
    mesh=stage('mesh',MeshV3(),epochs)
    initial=clone(mesh);mesh.cpu();torch.cuda.empty_cache()
    dashboard(phase='INITIAL_TRAINING',stage='photo')
    def photo_epoch(model,epoch):
        try:
            mesh.to(device)
            show_preview(model,mesh,rows,loaders['validation'],device,f'Initialisation Photo — époque {epoch}, IA 3D entraînée sur le prior')
        except Exception as e:
            print('Apercu initial indisponible : '+type(e).__name__,flush=True)
        finally:mesh.cpu();torch.cuda.empty_cache()
    photo=stage('photo',PhotoV4(),epochs,on_epoch=photo_epoch)
    del mesh
    mesh=stage('mesh-adapt',MeshV3(),max(2,epochs//4),photo,initial,on_epoch=lambda model,epoch:show_preview(photo,model,rows,loaders['validation'],device,f'Adaptation 3D — époque {epoch}'))
    return photo,mesh

def counts(rows):
    return {s:sum(r['split']==s for r in rows) for s in ('train','validation','test')}

def collect(budget,**kwargs):
    try:return collect_round(budget,**kwargs)
    except (OSError,ValueError,RuntimeError) as e:
        print('Collecte indisponible : '+type(e).__name__+' ; conservation des references locales.',flush=True)
        return 'OFFLINE',valid_records(read_state())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cycles',type=int,default=0,help='0 = continu')
    parser.add_argument('--bootstrap-epochs',type=int,default=8)
    parser.add_argument('--budget',type=int,default=8)
    parser.add_argument('--pause',type=int,default=120)
    a=parser.parse_args()
    if a.cycles<0 or a.bootstrap_epochs<1 or not 1<=a.budget<=12 or a.pause<30:raise ValueError('Invalid automatic training limits')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    AUTO.mkdir(parents=True,exist_ok=True);WEIGHTS.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(AUTO).free<MIN_FREE:dashboard(force=True,status='DISK_LOW',phase='FINISHED');return 2
    device='cuda';torch.manual_seed(42);random.seed(42)
    dashboard(dataset='COLORSHIFT_WEAK_REAL',focus='both',photo_architecture='MULTI_REFERENCE_128',phase='CORPUS')
    init_preview()
    status,rows=collect(a.budget)
    print('Apprentissage autonome : aucune dependance 3DRealCar. Geometrie procedurale originale + photos reelles faiblement supervisees.',flush=True)
    manifest=build_prior(PRIOR_ROOT,count=60,seed=2026,size=64)
    data=load_manifest(manifest);ds=digest(manifest)
    if data['origin']!='COLORSHIFT_SYNTHETIC':raise ValueError('Invalid procedural prior')
    loaders={s:DataLoader(Vehicles(manifest,data['samples'],s),batch_size=1,shuffle=s=='train',num_workers=0) for s in ('train','validation','test')}
    active=load_active(ds,device)
    if active is None:
        photo,mesh=bootstrap(loaders,ds,device,a.bootstrap_epochs,rows)
        initial=synthetic_metrics(photo,mesh,loaders['validation'],device)
        info=publish(photo,mesh,ds,0,0,initial,None,counts(rows))
    else:photo,mesh,info=active
    show_preview(photo,mesh,rows,loaders['validation'],device,'Paire conservée — cycle '+str(info.get('cycle',0)))
    state_path=AUTO/'training-state.json'
    state=json.loads(state_path.read_text(encoding='utf-8')) if state_path.is_file() else {}
    cycle=max(int(state.get('cycle',0)),int(info.get('cycle',0)))
    weak_cycles=int(info.get('weak_cycles',0));yes=no=0;run=0
    while not a.cycles or run<a.cycles:
        if shutil.disk_usage(AUTO).free<MIN_FREE or status=='DISK_LOW':
            dashboard(force=True,status='DISK_LOW',phase='FINISHED');return 0
        cycle+=1;run+=1
        real_train=diverse(rows,'train',12,seed=731+cycle)
        real_val=diverse(rows,'validation',6)
        c=counts(rows)
        dashboard(cycle=cycle,samples=len(data['samples']),collection_status=status,weak_photos=len(rows),weak_models=len({model_group(r['group']) for r in rows}),weak_validation=c['validation'],weak_test=c['test'],weak_cycles=weak_cycles,accepted=yes,rejected=no)
        if len(real_train)>=2 and len(real_val)>=2:
            old_photo=clone(photo);old_mesh=clone(mesh)
            dashboard(phase='VALIDATION',stage='both',decision='PENDING')
            old=synthetic_metrics(photo,mesh,loaders['validation'],device)
            old_real=real_metrics(photo,mesh,real_val,device,rows)
            # Replay calibrated procedural tasks. Real photographs do not
            # supply trusted unseen targets or occupancy labels.
            dashboard(phase='TRAINING',stage='photo')
            score(photo,loaders['train'],'photo',device,optim=torch.optim.AdamW(photo.parameters(),lr=5e-5))
            dashboard(phase='TRAINING',stage='mesh')
            score(mesh,loaders['train'],'mesh-adapt',device,photo,torch.optim.AdamW(mesh.parameters(),lr=5e-5))
            fit_real(photo,mesh,real_train,device,rows)
            dashboard(phase='VALIDATION',stage='both')
            new=synthetic_metrics(photo,mesh,loaders['validation'],device)
            new_real=real_metrics(photo,mesh,real_val,device,rows)
            decision=accepted(old,new,old_real,new_real)
            if decision:
                weak_cycles+=1;yes+=1
                info=publish(photo,mesh,ds,cycle,weak_cycles,new,new_real,c)
                keep=new;real_keep=new_real
                show_preview(photo,mesh,rows,loaders['validation'],device,f'Cycle {cycle} — candidat accepté, exercice TRAIN',real_train[-1])
            else:
                no+=1
                show_preview(photo,mesh,rows,loaders['validation'],device,f'Cycle {cycle} — candidat rejeté, exercice TRAIN (poids non conservés)',real_train[-1])
                photo.load_state_dict(old_photo);mesh.load_state_dict(old_mesh)
                keep=old;real_keep=old_real
            del old_photo,old_mesh
            dashboard(force=True,phase='CYCLE_DONE',stage='both',decision='ACCEPTED' if decision else 'REJECTED',scores=keep,candidate=new,accepted=yes,rejected=no,weak_cycles=weak_cycles,weak_photo_loss=real_keep['photo_visible_loss'],weak_mesh_loss=real_keep['mesh_silhouette_loss'])
            print('Cycle '+str(cycle)+' : '+('ACCEPTE' if decision else 'REJETE')+' | validation reelle '+json.dumps(real_keep)+' | validation prior '+json.dumps(keep),flush=True)
            record={'cycle':cycle,'decision':'ACCEPTED' if decision else 'REJECTED','synthetic_validation':keep,'real_weak_validation':real_keep,'candidate_synthetic':new,'candidate_real_weak':new_real,'reference_counts':c}
        else:
            print(f'Collecte en cours : {len(real_train)} groupes train / {len(real_val)} groupes validation. Pas de validation reelle suffisante pour modifier les poids.',flush=True)
            show_preview(photo,mesh,rows,loaders['validation'],device,f'Cycle {cycle} — collecte, pas de mise à jour des poids')
            record={'cycle':cycle,'decision':'WAITING_FOR_REAL_VALIDATION','reference_counts':c}
        with (AUTO/'cycles.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
        save(state_path,{'cycle':cycle,'weak_cycles':weak_cycles})
        if a.cycles and run>=a.cycles:break
        if status in ('EXHAUSTED','CACHE_FULL') and (len(real_train)<2 or len(real_val)<2):
            print('Catalogue epuise ou limite de cache atteinte ; pas assez de validation. Arret propre.',flush=True)
            dashboard(force=True,status='WAITING',phase='FINISHED');return 2
        time.sleep(max(a.pause,600) if status in ('RATE_LIMITED','OFFLINE','COLLECTION_ERROR','EXHAUSTED','CACHE_FULL') else a.pause)
        # Release learned models during detector acquisition to limit VRAM use.
        photo.cpu();mesh.cpu();torch.cuda.empty_cache()
        status,rows=collect(a.budget)
        photo.to(device);mesh.to(device)
    dashboard(phase='TEST',stage='both')
    tested=synthetic_metrics(photo,mesh,loaders['test'],device)
    real_test=real_metrics(photo,mesh,diverse(rows,'test',6),device,rows)
    save(AUTO/'test-report.json',{'synthetic_test_iou':tested,'real_weak_test_loss':real_test,'qualified':False,'weak_cycles':weak_cycles})
    dashboard(force=True,status='COMPLETE',phase='FINISHED',test_scores=tested)
    return 0
if __name__=='__main__':raise SystemExit(main())
