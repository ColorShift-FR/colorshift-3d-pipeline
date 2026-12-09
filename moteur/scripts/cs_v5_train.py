"""Photo-first V5 autonomous training. Separate photo checkpoint and delayed 3D adaptation."""
import argparse,math,random,shutil,time
from pathlib import Path
import torch
import torch.nn.functional as F
from cs_v4_auto import collect,PRIOR_ROOT,build_prior,MIN_FREE,model_group
from cs_dataset import load_manifest,safe_path,digest
from cs_v4_models import cameras,VIEWS20,pose_features
from cs_v4_train import clone,Vehicles,score
from cs_models import VIEWS
from model3d.network import MeshV3
from photo.network_v5 import PhotoV5,all_views,VERSION
from photo.losses_v5 import appearance,angle_loss,view_quality,target_quality
from photo.perceptual_v5 import load_perceptual
from photo.data_v5 import rgba,reference,exercises,real_tensors,self_exercises
from train_colorshift import atomic_torch
from cs_reference_download import save
from cs_training_dashboard import update as dashboard
from cs_training_preview import init_preview,publish_preview
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'local'/'v5-weights'
MODE='PHOTO_FIRST_WEAK_V5'
METRICS_VERSION=3
def calibrated(manifest,row,rng,device):
    targets=rng.sample(range(20),2)
    ref_indices=rng.sample([j for j in range(20) if j not in targets],rng.choice([2,4]))
    refs=torch.stack([reference(rgba(safe_path(manifest.parent,row['images'][VIEWS.index(VIEWS20[j])]),256)) for j in ref_indices])[None].to(device)
    poses=torch.stack([pose_features(VIEWS20[j]) for j in ref_indices])[None].to(device)
    target=torch.stack([rgba(safe_path(manifest.parent,row['images'][VIEWS.index(VIEWS20[j])])) for j in targets]).to(device)
    return refs,poses,cameras(device)[targets][None],target
def real_loss(model,ex,device,perceptual=None):
    refs,poses,target,held=real_tensors(ex,device)
    with torch.no_grad():
        guesses=F.interpolate(all_views(model,refs,poses,resolution=256)[0],size=(128,128),mode='bilinear',align_corners=False)
        j=min(range(20),key=lambda i:float(appearance(guesses[i:i+1],target[None],align=True)))
    pred=model(refs,cameras(device)[None,j:j+1],poses)[0]
    # Compare at native 256 when available; the canonical crop at native
    # scale is already stored by the collector. No fabricated high-res targets.
    from shared.weak import canonical
    size=min(256,target.shape[-1])
    p=canonical(pred[0],size)[None];t=canonical(target,size)[None]
    loss=appearance(p,t)
    metrics=target_quality(p,t)
    if perceptual is not None:
        lp,sim=perceptual(p,t)
        loss=loss+.25*lp+.2*(1-sim)
        metrics.update(lpips=float(lp.detach()),dino=float(sim.detach()))
    return loss,refs,poses,target,metrics
@torch.no_grad()
def evaluate(model,manifest,rows,held,device,perceptual=None):
    model.eval();rng=random.Random(519);cal=[];q=[];real=[];photo=[]
    for row in rows:
        refs,poses,cam,target=calibrated(manifest,row,rng,device)
        pred=model(refs,cam,poses)[0]
        cal.append(float(appearance(pred,target)+angle_loss(pred,target)))
    for ex in held:
        loss,refs,poses,target,m=real_loss(model,ex,device,perceptual)
        real.append(float(loss));photo.append(m)
        q.append(view_quality(all_views(model,refs,poses,resolution=256)[0]))
    def mean(rows,key,default=None):
        return sum(x[key] for x in rows)/len(rows) if rows and all(key in x for x in rows) else default
    return dict(metrics_version=METRICS_VERSION,calibrated_loss=sum(cal)/len(cal),
                heldout_loss=sum(real)/len(real) if real else None,
                heldout_groups=len({model_group(x[1]['group']) for x in held}),
                heldout_count=len(held),diversity=mean(q,'diversity',0.),detail=mean(q,'detail',0.),
                passed_fraction=mean(q,'passed',0.),iou=mean(photo,'iou'),
                rgb_error=mean(photo,'rgb_error'),texture_ratio=mean(photo,'texture_ratio'),
                lpips=mean(photo,'lpips'),dino=mean(photo,'dino'))
def objective(m):
    return (0.25*m['calibrated_loss']+4*m['heldout_loss'] if m['heldout_loss'] is not None else m['calibrated_loss'])+2*(1-m['passed_fraction'])
def ready(m):
    # Provisional proxy thresholds: not a claim of photorealism or identity.
    return (m.get('metrics_version')==METRICS_VERSION and m['heldout_groups']>=2
            and m['heldout_loss'] is not None and m['heldout_loss']<=.85
            and m['passed_fraction']>=.8 and m['diversity']>=.035 and m['detail']>=.015
            and m.get('iou') is not None and m['iou']>=.70
            and m.get('rgb_error') is not None and m['rgb_error']<=.18
            and m.get('texture_ratio') is not None and .5<=m['texture_ratio']<=2.
            and m.get('lpips') is not None and m['lpips']<=.25
            and m.get('dino') is not None and m['dino']>=.75)
def checkpoint(path,model,ds,cycle,metrics):
    atomic_torch(path,dict(version=VERSION,dataset=ds,stage='photo',origin='COLORSHIFT_RANDOM_INIT',weights=clone(model),cycle=cycle,metrics=metrics,training_mode=MODE))
def load_photo(path,ds,device):
    model=PhotoV5()
    if path.is_file():
        c=torch.load(path,map_location='cpu',weights_only=True)
        if c.get('version')!=VERSION or c.get('dataset')!=ds or c.get('origin')!='COLORSHIFT_RANDOM_INIT':raise ValueError('Incompatible V5 checkpoint')
        model.load_state_dict(c['weights']);return model.to(device),int(c['cycle'])
    return model.to(device),0
def preview(model,mesh,ex,manifest,row,device,status):
    try:
        if ex:
            refs,poses,target,held=real_tensors(ex,device);meta=ex[0];name=ex[1]['group']
            if not held:target=None;status+=' — auto-reconstruction visible (pas une validation)'
        else:
            refs,poses,cam,targets=calibrated(manifest,row,random.Random(42),device);target=targets[0];meta=[];name='Véhicule procédural fictif'
        publish_preview(model,mesh,refs,poses,name,status,meta,view_fn=all_views,heldout=target,photo_gate=view_quality)
    except Exception as e:print('Apercu V5 indisponible : '+type(e).__name__,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--cycles',type=int,default=0);p.add_argument('--budget',type=int,default=8);p.add_argument('--pause',type=int,default=120);a=p.parse_args()
    if a.cycles<0 or not 1<=a.budget<=12 or a.pause<30:raise ValueError('Invalid limits')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    WEIGHTS.mkdir(parents=True,exist_ok=True);device='cuda';torch.manual_seed(42)
    perceptual=load_perceptual(device)
    init_preview()
    manifest=build_prior(PRIOR_ROOT,count=60,seed=2026,size=64);ds=digest(manifest);data=load_manifest(manifest)
    prior={s:[r for r in data['samples'] if r['split']==s] for s in ('train','validation','test')}
    model,cycle=load_photo(WEIGHTS/'working.pt',ds,device)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4);run=0
    while not a.cycles or run<a.cycles:
        if shutil.disk_usage(WEIGHTS).free<MIN_FREE:dashboard(force=True,status='DISK_LOW',phase='FINISHED');return 2
        model.cpu();torch.cuda.empty_cache();status,rows=collect(a.budget);model.to(device)
        cycle+=1;run+=1;rng=random.Random(731+cycle)
        tr=exercises(rows,'train',731+cycle,20,True)+self_exercises(rows,'train',901+cycle,8)
        rng.shuffle(tr)
        val=exercises(rows,'validation',519,12,False)
        dashboard(dataset='COLORSHIFT_WEAK_REAL',photo_architecture='SPATIAL_REFERENCE_256',focus='photo',stage='photo',cycle=cycle,phase='TRAINING',weak_photos=len(rows),weak_validation=sum(r['split']=='validation' for r in rows),weak_test=sum(r['split']=='test' for r in rows),weak_models=len({r['group'] for r in rows}),collection_status=status)
        # Compare on the same held-out exercises each cycle, independently of mesh.
        best_path=WEIGHTS/'photo.pt'
        previous=None
        if best_path.is_file():
            best,_=load_photo(best_path,ds,device);previous=evaluate(best,manifest,prior['validation'],val,device,perceptual);del best
        model.train();tasks=prior['train'].copy();rng.shuffle(tasks)
        steps=max(len(tr),24) if not tr else max(len(tr),48)
        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            if tr:
                ex=tr[i%len(tr)]
                loss,*_=real_loss(model,ex,device,perceptual);kind='photo reelle cachee' if ex[2] else 'auto-reconstruction visible'
            else:
                refs,poses,cam,target=calibrated(manifest,tasks[i%len(tasks)],rng,device)
                pred=model(refs,cam,poses)[0];loss=appearance(pred,target)+2*angle_loss(pred,target);kind='angles calibres fictifs'
            if not torch.isfinite(loss):raise ValueError('Nonfinite V5 loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            # Keep calibrated pose supervision, but prioritize real appearance 3:1.
            if tr and i%3==2:
                opt.zero_grad(set_to_none=True)
                refs,poses,cam,target=calibrated(manifest,tasks[i%len(tasks)],rng,device)
                pred=model(refs,cam,poses)[0];p=appearance(pred,target)+2*angle_loss(pred,target);p.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            print(f'Photo V5 | {i+1}/{steps} | {kind} | perte {float(loss.detach()):.4f}',flush=True)
            dashboard(batch=i+1,batches=steps,train_loss=float(loss.detach()))
        dashboard(phase='VALIDATION')
        metrics=evaluate(model,manifest,prior['validation'],val,device,perceptual)
        checkpoint(WEIGHTS/'working.pt',model,ds,cycle,metrics)
        accepted=previous is None or objective(metrics)<objective(previous)
        if accepted:checkpoint(best_path,model,ds,cycle,metrics)
        elif best_path.is_file():
            best,old_cycle=load_photo(best_path,ds,device)
            checkpoint(best_path,best,ds,old_cycle,previous);del best
        # Preview current candidate even if not promoted. Never send collapsed
        # views to geometry, including the diagnostic gallery.
        mesh=None
        retained_metrics=metrics if accepted else previous
        # Continue adapting the retained Photo checkpoint even if a later candidate is rejected.
        retained=model if accepted else None
        if ready(retained_metrics):
            if retained is None:retained,_=load_photo(best_path,ds,device)
            photo_cycle=int(torch.load(best_path,map_location='cpu',weights_only=True)['cycle'])
            mesh=MeshV3().to(device)
            mesh_path=WEIGHTS/'mesh.pt'
            mesh_work=WEIGHTS/'mesh-working.pt'
            resume=mesh_work if mesh_work.is_file() else mesh_path
            if resume.is_file():
                c=torch.load(resume,map_location='cpu',weights_only=True)
                if c.get('dataset')==ds:mesh.load_state_dict(c['weights'])
            loader=DataLoader(Vehicles(manifest,data['samples'],'train'),batch_size=1,shuffle=True)
            # Calibrated prior only: no unverified real target occupancy.
            dashboard(stage='mesh',focus='both',phase='TRAINING')
            score(mesh,loader,'mesh','cuda',optim=torch.optim.AdamW(mesh.parameters(),lr=1e-4))
            # Adapt only on generated batches passing the same per-vehicle gate.
            from cs_models import mesh_loss
            mesh.train();mopt=torch.optim.AdamW(mesh.parameters(),lr=5e-5);used=0
            for refs,poses,_,vox in loader:
                views=all_views(retained,refs.to(device),poses.to(device),resolution=256)
                if not view_quality(views[0])['passed']:continue
                mopt.zero_grad(set_to_none=True);l=mesh_loss(mesh(views),vox.to(device));l.backward();mopt.step();used+=1
            # Measure generated-view geometry on untouched procedural validation.
            mesh.eval();values=[]
            with torch.no_grad():
                for refs,poses,_,vox in DataLoader(Vehicles(manifest,data['samples'],'validation'),batch_size=1):
                    v=all_views(retained,refs.to(device),poses.to(device),resolution=256)
                    if not view_quality(v[0])['passed']:continue
                    p=mesh(v).sigmoid().cpu()>.5;t=vox>.5
                    values.append(float((p&t).sum()/(p|t).sum().clamp_min(1)))
            candidate_mesh=dict(metrics_version=METRICS_VERSION,version=VERSION,dataset=ds,stage='mesh',origin='COLORSHIFT_RANDOM_INIT',weights=clone(mesh),photo_cycle=photo_cycle,validation_iou=sum(values)/len(values) if values else 0.)
            atomic_torch(mesh_work,candidate_mesh)
            if used and len(values)>=4 and candidate_mesh['validation_iou']>=.60:
                previous_mesh=torch.load(mesh_path,map_location='cpu',weights_only=True) if mesh_path.is_file() else {}
                if previous_mesh.get('metrics_version')!=METRICS_VERSION or previous_mesh.get('photo_cycle')!=photo_cycle or candidate_mesh['validation_iou']>=previous_mesh.get('validation_iou',0):atomic_torch(mesh_path,candidate_mesh)
                else:mesh.load_state_dict(previous_mesh['weights'])
            else:mesh=None
            if retained is not model:
                # Gallery shows the current photo candidate; a different retained
                # photo cycle must not be presented as its matching reconstruction.
                mesh=None
            del retained
        save(WEIGHTS/'report.json',dict(version=VERSION,cycle=cycle,metrics=metrics,accepted=accepted,photo_ready=ready(retained_metrics),candidate_photo_ready=ready(metrics),qualified=False))
        preview(model,mesh,val[0] if val else next((x for x in tr if x[2]),tr[0] if tr else None),manifest,prior['validation'][0],device,'Cycle '+str(cycle)+' — '+(('Photo validee experimentalement' if ready(metrics) else 'Meilleur candidat, Photo NON VALIDEE') if accepted else 'Candidat non retenu')+' — '+('3D en adaptation' if mesh is not None else '3D suspendue'))
        dashboard(force=True,phase='CYCLE_DONE',stage='photo',decision='ACCEPTED' if accepted else 'REJECTED',validation_loss=objective(metrics),photo_heldout=metrics['heldout_loss'],photo_diversity=metrics['diversity'],photo_detail=metrics['detail'],photo_heldout_groups=metrics['heldout_groups'],photo_gate='PASSED' if ready(retained_metrics) else 'BLOCKED')
        print('Validation Photo V5 : '+str(metrics)+' | 3D '+('autorisee' if ready(retained_metrics) else 'bloquee'),flush=True)
        del mesh
        if a.cycles and run>=a.cycles:break
        time.sleep(max(a.pause,600) if status in ('RATE_LIMITED','OFFLINE','COLLECTION_ERROR','EXHAUSTED','CACHE_FULL') else a.pause)
    dashboard(force=True,status='COMPLETE',phase='FINISHED');return 0
if __name__=='__main__':raise SystemExit(main())
