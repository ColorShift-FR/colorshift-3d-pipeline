"""Photo-first V5 autonomous training. Separate photo checkpoint and delayed 3D adaptation."""
import argparse,math,random,shutil,time,json,os
from pathlib import Path
import torch
import torch.nn.functional as F
from cs_v4_auto import collect,PRIOR_ROOT,build_prior,MIN_FREE,model_group
from cs_random_references import read_state,valid_records
from cs_dataset import load_manifest,safe_path,digest
from cs_v4_models import pose_features,VIEWS20 as LEGACY_VIEWS
from photo.views9 import cameras9 as cameras,VIEWS9 as VIEWS20,nearest9,reflect_pose,mirrored_label
from cs_v4_train import clone,Vehicles,score
from cs_models import VIEWS
from model3d.network import MeshV3
from photo.network_v5 import PhotoV5,all_views9 as all_views,VERSION
from photo.losses_v5 import appearance,angle_loss,view_quality9 as view_quality,target_quality,pose_accuracy,labelled_angle_loss,labelled_angle_accuracy,calibrated_geometry_loss,detail_fidelity,observed_detail_score,photographic_loss,photographic_components,paired_view_structure
from cs_angle_labels import VIEWS as LABEL_VIEWS,attach_labels,valid_index,distant_indices,angle,training_label
from photo.refine_2k import patch_loss,render_2k
from photo.perceptual_v5 import load_perceptual
from photo.data_v5 import rgba,reference,exercises,real_tensors,self_exercises
from train_colorshift import atomic_torch
from cs_optim_state import pack_optim,restore_optim
from cs_mesh_pretrain import practice as practice_mesh
from cs_mesh_curriculum import cached_designs,photo_exercise
from cs_teacher_cache import TeacherWorker,distill
from cs_reference_pilot import PilotWorker
from cs_cfv_auto import CFVWorker,attach as attach_cfv
from cs_quality_restart import restart_once,MARKER
from cs_reference_download import save
from cs_training_dashboard import update as dashboard_update
from cs_parallel_collection import Collector,STATUS as COLLECTION_STATUS

def dashboard(**kwargs):
    return dashboard_update(async_sync=True,**kwargs)
from cs_training_preview import init_preview,publish_preview
from cs_preview_choice import choose_preview,read_choice
from torch.utils.data import DataLoader
from cs_turbo import Prefetch,AdaptiveBatch,env_int,observed_batch_key,order_real_blocks,move,loader_settings
ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'local'/'v6-2k-weights'
LEGACY=ROOT/'local'/'v5-weights'
MODE='PHOTO_FIRST_POSE_2K_V6'
METRICS_VERSION=15
ANGLE_LABELS=ROOT/'local'/'mobile'/'angle-labels'
assert tuple(LEGACY_VIEWS)==LABEL_VIEWS[:20]
COLLECTION_TIME_BUDGET=90

def collection_retry_delay(status,state,now=None):
    # Provider backoff must not stop local learning. Respect any persisted
    # Retry-After; the existing collector checks it again before downloads.
    if status=='RATE_LIMITED':
        return max(600,int(state.get('retry_after',0)-(time.time() if now is None else now))+1)
    if status in ('OFFLINE','COLLECTION_ERROR'):return 600
    if status in ('EXHAUSTED','CACHE_FULL'):return 1800
    return 0

class Vehicles9(Vehicles):
    def __getitem__(self,i):
        refs,poses,_,vox=super().__getitem__(i)
        from cs_dataset import image_tensor
        row=self.rows[i]
        views=torch.stack([image_tensor(safe_path(self.root,row['images'][VIEWS.index(v)])) for v in VIEWS20])
        return refs,poses,views,vox

def calibrated(manifest,row,rng,device,unknown_refs=False,extra_target=False):
    # Balanced supervision for opposite, quarter-turn and elevation changes.
    pairs={'opposite':[], 'turn':[], 'height':[]}
    for i,(a,e) in enumerate(VIEWS20):
        for j,(b,f) in enumerate(VIEWS20):
            if i>=j:continue
            delta=min((a-b)%360,(b-a)%360)
            if delta==180 and e==f:pairs['opposite'].append((i,j))
            elif 45<=delta<=120 and abs(e-f)<=20:pairs['turn'].append((i,j))
            elif e==90 or f==90:pairs['height'].append((i,j))
    targets=list(rng.choice(rng.choice([p for p in pairs.values() if p])))
    if extra_target:
        third=[i for i in (8,0,4,2,6) if i not in targets]
        targets.append(rng.choice(third))
    rng.shuffle(targets)
    ref_indices=rng.sample([j for j in range(9) if j not in targets],rng.choice([2,4]))
    refs=torch.stack([reference(rgba(safe_path(manifest.parent,row['images'][VIEWS.index(VIEWS20[j])]),256)) for j in ref_indices])[None].to(device)
    poses=torch.stack([pose_features(None,True) if unknown_refs else pose_features(VIEWS20[j]) for j in ref_indices])[None].to(device)
    target=torch.stack([rgba(safe_path(manifest.parent,row['images'][VIEWS.index(VIEWS20[j])])) for j in targets]).to(device)
    return refs,poses,cameras(device)[targets][None],target
def observed_rgb(target,device):
    image=F.interpolate(target[None],size=(512,512),mode='area' if target.shape[-1]>=512 else 'bilinear',**({} if target.shape[-1]>=512 else {'align_corners':False}))[0]
    return move(reference(image),device)

def real_loss(model,ex,device,perceptual=None,rng=None,validation=False,prepared=None,observed_override=None):
    if prepared is None:refs,poses,target,held=real_tensors(ex,device,weak_poses=not validation)
    else:
        refs,poses,target,held=prepared
        refs=move(refs,device);poses=move(poses,device)
    manual=valid_index(ex[1].get('angle_index'))
    label=ex[1].get('angle_index') if validation else training_label(ex[1])
    if not validation and rng is not None and rng.random()<.5:
        # Reflect the entire exercise, never change the pose without its pixels.
        refs=refs.flip(-1);poses=reflect_pose(poses);target=target.flip(-1)
        if valid_index(label):label=mirrored_label(label)
    native=getattr(model,'native_head',None) is not None
    resolution=512 if native and target.shape[-1]>=512 else 256
    low_target=F.interpolate(target[None],size=(min(resolution,target.shape[-1]),)*2,mode='area')[0].to(device)
    known=valid_index(label)
    if not validation and not known:
        # No camera evidence: reconstruct the observed photo with an auxiliary
        # head. Never turn a side photo into a target for a novel camera.
        if observed_override is None:
            observed_input=observed_rgb(target,device)
            observed=model.reconstruct_observed(observed_input[None],resolution=resolution) if native else model.reconstruct_observed(observed_input[None])
        else:observed=observed_override
        loss=appearance(observed,low_target[None])
        if native:loss=loss+photographic_loss(observed,low_target[None])
        if perceptual is not None:
            lp,sim=perceptual(F.interpolate(observed,size=low_target.shape[-2:],mode='bilinear',align_corners=False),low_target[None]);loss=loss+.25*lp+.2*(1-sim)
        level=0
        if target.shape[-1]>=512 and rng is not None:
            # Zero pose denotes the independent observed-photo task, not a
            # camera angle. Only the appearance encoder/head and HR stages learn.
            hr,level=patch_loss(model,observed,observed.new_zeros((1,4)),target,rng,joint=True,patches=1 if native else 2,full_512=True)
            if level:loss=loss+hr
        return loss,refs,poses,target,{'hr_level':level,'unposed':True}
    if known:j=nearest9(LABEL_VIEWS[label])
    else:
        # Unlabelled photos remain weak appearance supervision only.
        with torch.no_grad():
            guesses=all_views(model,refs,poses,resolution=128)[0]
            j=min(range(8),key=lambda i:float(appearance(guesses[i:i+1],low_target[None],align=True)))
    pred=model(refs,cameras(device)[None,j:j+1],poses,resolution=resolution)[0]
    # Compare at native 256 when available; the canonical crop at native
    # scale is already stored by the collector. No fabricated high-res targets.
    from shared.weak import canonical
    size=min(resolution,target.shape[-1])
    p=canonical(pred[0],size)[None];t=canonical(low_target,size)[None]
    # Catalogue cutouts already share a centered canvas. Cropping predictions
    # to their own mask alone hides size and framing errors from the optimizer.
    raw=F.interpolate(pred,size=(size,size),mode='area') if pred.shape[-1]!=size else pred
    aligned_loss=appearance(p,t)
    if held:
        loss=aligned_loss+.5*appearance(raw,low_target[None])
    else:
        # Same source, same pixels: learn visible wheels, lights, glazing and
        # exact foreground, not just a plausible average silhouette.
        loss=appearance(raw,low_target[None])+aligned_loss
    if manual and not validation:loss=loss+2*calibrated_geometry_loss(raw,low_target[None])
    if native and not validation:
        # Hidden views can differ in exact camera, lighting or trim; do not
        # overfit a pixel correspondence that has not been established.
        loss=loss+(.65*photographic_loss(p,t) if held else photographic_loss(raw,low_target[None]))
    metrics=target_quality(raw,low_target[None])
    if validation and manual and held and resolution==512:
        metrics['novel_detail_error']=observed_detail_score(p,t)
        sharp,structure,deficit=photographic_components(p,t)
        metrics.update(sharpness_error=float(sharp),structure_error=float(structure),blob_score=float(deficit))
    if manual:
        negatives=[k for k,(az,el) in enumerate(VIEWS20) if k!=j and (min((az-VIEWS20[j][0])%360,(VIEWS20[j][0]-az)%360)>=90 or abs(el-VIEWS20[j][1])>=45)]
        if negatives:
            if validation:
                # Score all separated candidate cameras, not just an easy one.
                wrong=all_views(model,refs,poses,resolution=128)[0][negatives]
                metrics['real_angle_pass']=float(all(labelled_angle_accuracy(pred,w[None],low_target[None]) for w in wrong))
            else:
                k=(rng or random).choice(negatives)
                wrong=model(refs,cameras(device)[None,k:k+1],poses,resolution=128)[0]
                loss=loss+4*labelled_angle_loss(pred,wrong,low_target[None])
        if not validation:
            logits=model.classify_angle(reference(low_target)[None])
            loss=loss+.15*F.cross_entropy(logits,torch.tensor([label],device=device))
    if perceptual is not None:
        lp,sim=perceptual(p,t)
        loss=loss+.25*lp+.2*(1-sim)
        metrics.update(lpips=float(lp.detach()),dino=float(sim.detach()))
    metrics['hr_level']=0
    cfv_observed=not validation and not held and valid_index(ex[1].get('cfv_angle')) and not manual
    if target.shape[-1]>=512 and rng is not None and (manual or cfv_observed):
        # Use the same coordinates as tiled inference.
        native_target=target
        base=pred
        pose=cameras(device)[j:j+1]
        seed=rng.randrange(2**30)
        hr,level=patch_loss(model,base,pose,native_target,random.Random(seed),last_only=validation,joint=not validation,patches=2 if validation or not native else 1,full_512=True)
        metrics['hr_level']=level
        if level:
            if validation and level==3:
                baseline,_=patch_loss(model,base,pose,native_target,random.Random(seed),baseline=True,last_only=True,patches=2,full_512=True)
                metrics['hr_loss']=float(hr);metrics['hr_baseline']=float(baseline)
            elif not validation:loss=loss+hr
    if not validation and not manual:loss=(.60 if valid_index(ex[1].get('cfv_angle')) else .35)*loss
    return loss,refs,poses,target,metrics
def backward_real_batch(model,items,device,perceptual=None):
    """True batched forward for compatible unposed photos; full per-photo losses.
    Deterministic exercise seeds allow OOM retries without changing augmentation.
    """
    overrides={}
    if all(observed_batch_key(ex) is not None for ex,prepared,seed in items):
        groups={}
        for i,(ex,prepared,seed) in enumerate(items):
            target=prepared[2]
            if random.Random(seed).random()<.5:target=target.flip(-1)
            resolution=512 if getattr(model,'native_head',None) is not None and target.shape[-1]>=512 else 256
            groups.setdefault(resolution,[]).append((i,observed_rgb(target,device)))
        for resolution,group in groups.items():
            batch=torch.stack([x for _,x in group])
            mixed=torch.device(device).type=='cuda' and torch.cuda.is_bf16_supported() and os.environ.get('COLORSHIFT_TURBO_BF16','1')!='0'
            with torch.autocast(device_type=torch.device(device).type,dtype=torch.bfloat16,enabled=mixed):
                pred=model.reconstruct_observed(batch,resolution=resolution)
            pred=pred.float()
            for j,(i,_) in enumerate(group):overrides[i]=pred[j:j+1]
    losses=[];reports=[]
    for i,(ex,prepared,seed) in enumerate(items):
        loss,_,_,_,m=real_loss(model,ex,device,perceptual,random.Random(seed),prepared=prepared,observed_override=overrides.get(i))
        if not torch.isfinite(loss):raise ValueError('Nonfinite real batch loss')
        losses.append(loss)
        reports.append(dict(loss=float(loss.detach()),hr_level=m['hr_level'],teacher=False,unposed=bool(m.get('unposed'))))
    torch.stack(losses).mean().backward()
    # Teacher graphs run separately, after freeing the main pixel graphs.
    del losses,overrides,loss
    for i,(ex,prepared,seed) in enumerate(items):
        teaching=distill(model,ex[1],prepared[2],device)
        if teaching is not None:
            value=.30*teaching
            if not torch.isfinite(value):raise ValueError('Nonfinite teacher loss')
            (value/len(items)).backward()
            reports[i]['loss']+=float(value.detach());reports[i]['teacher']=True
    return reports

@torch.no_grad()
def calibrated_gallery(manifest,row,device):
    # All nine target cameras are hidden: use other calibrated viewpoints.
    others=[v for v in VIEWS if v not in VIEWS20]
    picks=[others[i] for i in (0,len(others)//2,len(others)-1)]
    refs=torch.stack([reference(rgba(safe_path(manifest.parent,row['images'][VIEWS.index(v)]),256)) for v in picks])[None].to(device)
    poses=torch.stack([pose_features(None,True) for v in picks])[None].to(device)
    target=torch.stack([rgba(safe_path(manifest.parent,row['images'][VIEWS.index(v)]),128) for v in VIEWS20]).to(device)
    return refs,poses,target

@torch.no_grad()
def evaluate(model,manifest,rows,held,device,perceptual=None,observed_held=()):
    model.eval();rng=random.Random(519);cal=[];q=[];real=[];photo=[];pose_scores=[];gallery_iou=[];top_iou=[];gallery_order=[];observed_scores=[];observed_quality=[]
    for row in rows:
        refs,poses,cam,target=calibrated(manifest,row,rng,device)
        pred=model(refs,cam,poses)[0]
        cal.append(float(appearance(pred,target)+angle_loss(pred,target)))
        a=pose_accuracy(pred,target)
        if a is not None:pose_scores.append(float(a))
        refs,poses,cam,target=calibrated(manifest,row,rng,device,unknown_refs=True)
        pred=model(refs,cam,poses)[0]
        cal.append(float(appearance(pred,target)+angle_loss(pred,target)))
        a=pose_accuracy(pred,target)
        if a is not None:pose_scores.append(float(a))
    for row in rows:
        refs,poses,target=calibrated_gallery(manifest,row,device)
        pred=all_views(model,refs,poses,resolution=128)[0]
        pm=pred[:,3]>0;tm=target[:,3]>0
        scores=(pm&tm).sum((1,2))/(pm|tm).sum((1,2)).clamp_min(1)
        gallery_iou.append(float(scores.mean()));top_iou.append(float(scores[-1]))
        cal.append(float(calibrated_geometry_loss(pred,target)))
        pairs=[(i,(i+1)%8) for i in range(8)]+[(0,4),(2,8),(4,8)]
        gallery_order.extend(float(a) for i,j in pairs if (a:=pose_accuracy(pred[[i,j]],target[[i,j]])) is not None)
    for ex in held:
        loss,refs,poses,target,m=real_loss(model,ex,device,perceptual,rng,validation=True)
        real.append(float(loss));m['group']=model_group(ex[1]['group']);photo.append(m)
        q.append(view_quality(all_views(model,refs,poses,chunk=1,resolution=512 if model.native_head is not None else 256)[0]))
    # Separate held-out same-photo task, including cars without multiview labels.
    # It measures visible detail only, not the ability to invent new views.
    if getattr(model,'native_head',None) is not None:
        for ex in observed_held:
            target=rgba(Path(ex[1]['target']))
            if target.shape[-1]<512:continue
            actual=F.interpolate(target[None],size=(512,512),mode='area').to(device)
            observed=model.reconstruct_observed(reference(actual[0])[None],resolution=512)
            observed_scores.append(observed_detail_score(observed,actual))
            sharp,structure,deficit=photographic_components(observed,actual)
            observed_quality.append(dict(sharpness_error=float(sharp),structure_error=float(structure),blob_score=float(deficit)))
    def mean(rows,key,default=None):
        return sum(x[key] for x in rows)/len(rows) if rows and all(key in x for x in rows) else default
    hr=[m for m in photo if 'hr_loss' in m]
    labelled=[m for m in photo if 'real_angle_pass' in m]
    detail_scores=[m for m in photo if 'novel_detail_error' in m]
    return dict(metrics_version=METRICS_VERSION,calibrated_loss=sum(cal)/len(cal),
                observed_detail_error=sum(observed_scores)/len(observed_scores) if observed_scores else None,observed_detail_count=len(observed_scores),
                novel_detail_error=mean(detail_scores,'novel_detail_error'),novel_detail_count=len(detail_scores),
                sharpness_error=mean(detail_scores,'sharpness_error'),structure_error=mean(detail_scores,'structure_error'),blob_score=mean(detail_scores,'blob_score'),
                observed_sharpness_error=mean(observed_quality,'sharpness_error'),observed_structure_error=mean(observed_quality,'structure_error'),observed_blob_score=mean(observed_quality,'blob_score'),
                gallery_iou=sum(gallery_iou)/len(gallery_iou),top_iou=sum(top_iou)/len(top_iou),gallery_order=sum(gallery_order)/max(1,len(gallery_order)),
                pose_accuracy=sum(pose_scores)/max(1,len(pose_scores)),pose_count=len(pose_scores),
                real_angle_count=len(labelled),real_angle_groups=len({m['group'] for m in labelled}),real_angle_accuracy=mean(labelled,'real_angle_pass'),
                hr_2k_steps=int(model.hr_steps[2]),joint_hr_2k_steps=int(model.joint_hr_steps[2]),parameters=sum(p.numel() for p in model.parameters()),hr_val_count=len(hr),hr_val_groups=len({m['group'] for m in hr}),hr_loss=mean(hr,'hr_loss'),hr_baseline=mean(hr,'hr_baseline'),
                heldout_loss=sum(real)/len(real) if real else None,
                heldout_groups=len({model_group(x[1]['group']) for x in held}),
                heldout_count=len(held),diversity=mean(q,'diversity',0.),detail=mean(q,'detail',0.),
                passed_fraction=mean(q,'passed',0.),intact_gallery_fraction=(sum(x.get('connected_min',0.)>=.9 for x in q)/len(q) if q else None),iou=mean(photo,'iou'),
                rgb_error=mean(photo,'rgb_error'),texture_ratio=mean(photo,'texture_ratio'),
                lpips=mean(photo,'lpips'),dino=mean(photo,'dino'))
def objective(m):
    observed=m.get('observed_detail_error');novel=m.get('novel_detail_error');texture=m.get('texture_ratio')
    detail_penalty=(3*observed if observed is not None else 0.)+(4*novel if novel is not None else 0.)+(3*abs(math.log(max(.01,texture))) if texture is not None else 0.)
    quality_penalty=sum(weight*m[key] for key,weight in (('observed_sharpness_error',2),('observed_structure_error',2),('observed_blob_score',2),('sharpness_error',3),('structure_error',3),('blob_score',3)) if m.get(key) is not None)
    return quality_penalty+detail_penalty+(2*m['calibrated_loss']+2*m['heldout_loss'] if m['heldout_loss'] is not None else 2*m['calibrated_loss'])+2*(1-m['passed_fraction'])+2*(1-(m.get('intact_gallery_fraction') or 0.))+2*(1-m['pose_accuracy'])+3*(1-m.get('gallery_order',0))+2*(1-m.get('top_iou',0))+2*(1-m.get('gallery_iou',0))+(m['hr_loss'] or 0.)+.5*(m['hr_2k_steps']==0)+(2*(1-m['real_angle_accuracy']) if m.get('real_angle_accuracy') is not None else 0.)
def ready(m):
    # Provisional proxy thresholds: not a claim of photorealism or identity.
    return (m.get('metrics_version')==METRICS_VERSION and m['heldout_groups']>=2
            and m['heldout_loss'] is not None and m['heldout_loss']<=.85
            and m['passed_fraction']>=.8 and (m.get('intact_gallery_fraction') or 0.)>=.8 and m['diversity']>=.05 and m['detail']>=.015
            and m.get('gallery_iou',0)>=.65 and m.get('top_iou',0)>=.60 and m.get('gallery_order',0)>=.80
            and m.get('pose_count',0)>=4 and m.get('pose_accuracy',0)>=.8
            and m.get('real_angle_count',0)>=4 and m.get('real_angle_groups',0)>=2
            and m.get('real_angle_accuracy') is not None and m['real_angle_accuracy']>=.75
            and m.get('hr_2k_steps',0)>=20 and m.get('joint_hr_2k_steps',0)>=20 and m.get('hr_val_count',0)>=2 and m.get('hr_val_groups',0)>=2
            and m.get('hr_loss') is not None and m.get('hr_baseline') is not None and m['hr_loss']<m['hr_baseline']
            and m.get('iou') is not None and m['iou']>=.70
            and m.get('rgb_error') is not None and m['rgb_error']<=.18
            and m.get('texture_ratio') is not None and .70<=m['texture_ratio']<=1.50
            and m.get('observed_detail_count',0)>=2 and m.get('observed_detail_error') is not None and m['observed_detail_error']<=.32
            and m.get('novel_detail_error') is not None and m['novel_detail_error']<=.48
            and m.get('novel_detail_count',0)>=2
            and m.get('sharpness_error') is not None and m['sharpness_error']<=.38
            and m.get('structure_error') is not None and m['structure_error']<=.42
            and m.get('blob_score') is not None and m['blob_score']<=.35
            and m.get('lpips') is not None and m['lpips']<=.25
            and m.get('dino') is not None and m['dino']>=.75)
def checkpoint(path,model,ds,cycle,metrics,optim=None):
    data=dict(version=VERSION,dataset=ds,stage='photo',origin='COLORSHIFT_RANDOM_INIT',weights=clone(model),cycle=cycle,metrics=metrics,training_mode=MODE)
    if optim is not None:data['optimizer']=pack_optim(model,optim)
    atomic_torch(path,data)
def load_photo(path,ds,device,resume_state=None,expert=False):
    model=PhotoV5(expert=expert)
    if path.is_file():
        c=torch.load(path,map_location='cpu',weights_only=True)
        if c.get('version')!=VERSION or c.get('dataset')!=ds or c.get('origin')!='COLORSHIFT_RANDOM_INIT':raise ValueError('Incompatible V5 checkpoint')
        migrated=model.load_compatible(c['weights'])
        if migrated:print('Poids conserves ; nouveaux parametres compatibles initialises.',flush=True)
        if resume_state is not None:resume_state['optimizer']=c.get('optimizer')
        if resume_state is not None:resume_state['teacher_updates']=int(c.get('metrics',{}).get('teacher_updates',0))
        return model.to(device),int(c['cycle'])
    if path.name=='working.pt' and not (path.parent/MARKER).exists() and (LEGACY/'working.pt').is_file():
        old=torch.load(LEGACY/'working.pt',map_location='cpu',weights_only=True)
        if old.get('version')==5 and old.get('dataset')==ds and old.get('origin')=='COLORSHIFT_RANDOM_INIT':
            missing,unexpected=model.load_state_dict(old['weights'],strict=False)
            if unexpected or any(not k.startswith(('view_embed.','view_cond.','view_seed.','hr_stages.','hr_steps','angle_head.','top_','geometry.','geometry_mix.','observed_head.','detail_encoder.','capacity_decoder.','joint_hr_steps','expert.','teacher_heads.')) for k in missing):raise ValueError('Unsafe V5 migration')
            print('Poids V5 transferes ; nouveaux etages et validation 2K a apprendre.',flush=True)
    return model.to(device),0
def preview(model,mesh,ex,manifest,row,device,status):
    try:
        if ex:
            refs,poses,target,held=real_tensors(ex,device);meta=ex[0];name=ex[1]['group']
            if not held:target=None;status+=' — auto-reconstruction visible (pas une validation)'
        else:
            refs,poses,cam,targets=calibrated(manifest,row,random.Random(42),device);target=targets[0];meta=[];name='Véhicule procédural fictif'
        status+=' — apprentissage 512/1024/2048 : '+str(model.hr_steps.tolist())+' exercices ; 9 perspectives ; volume 32³ ; décodeur natif 512 px ; raffinement 2K conjoint'
        hr_example=None
        if int(model.hr_steps[2])>0:
            with torch.no_grad():
                pose=cameras(device)[:1]
                base=model(refs,pose[None],poses,resolution=512 if model.native_head is not None else 256)[:,0]
                hr_example=render_2k(model,base,pose)
        publish_preview(model,mesh,refs,poses,name,status,meta,view_fn=lambda m,r,p:all_views(m,r,p,chunk=1,resolution=512 if m.native_head is not None else 256),heldout=target,photo_gate=view_quality,hr_example=hr_example,camera_views=VIEWS20)
        return True
    except Exception as e:print('Apercu V5 indisponible : '+type(e).__name__,flush=True);return False
def mobile_stop_requested():
    import json,os
    token=os.environ.get('CS_WORKER_RUN_ID')
    if not token:return False
    try:
        d=json.loads((ROOT/'local'/'mobile'/'stop.json').read_text(encoding='utf-8'))
        return d.get('run_id')==token and str(d.get('pid'))==os.environ.get('CS_WORKER_PID')
    except (OSError,ValueError,AttributeError):return False

def wait_for_mobile_resume():
    # A pause takes effect only at a cycle boundary, after saved weights.
    import json
    flag=ROOT/'local'/'mobile'/'control.json'
    announced=False
    while True:
        if mobile_stop_requested():return False
        try:paused=json.loads(flag.read_text(encoding='utf-8')).get('pause_requested') is True
        except (OSError,ValueError,AttributeError):paused=False
        if not paused:
            if announced:dashboard(force=True,status='RUNNING',phase='CYCLE_DONE')
            return True
        if not announced:
            print('ColorShift Mobile : pause au point de sauvegarde. Reprendre depuis le mobile.',flush=True)
            announced=True
        dashboard(status='WAITING',phase='CYCLE_DONE')
        time.sleep(5)

def main():
    p=argparse.ArgumentParser();p.add_argument('--cycles',type=int,default=0);p.add_argument('--budget',type=int,default=8);p.add_argument('--pause',type=int,default=0);a=p.parse_args()
    if a.cycles<0 or not 1<=a.budget<=12 or a.pause<0:raise ValueError('Invalid limits')
    if mobile_stop_requested():return 130
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    WEIGHTS.mkdir(parents=True,exist_ok=True);device='cuda';torch.manual_seed(42)
    perceptual=load_perceptual(device)
    if restart_once(WEIGHTS,ROOT/'local'/'apprentissage'):
        print('V14 : nouveau reseau Photo et optimiseur, cycle 0 ; ancienne experience archivee dans pre-v14.',flush=True)
    init_preview()
    manifest=build_prior(PRIOR_ROOT,count=60,seed=2026,size=64);ds=digest(manifest);data=load_manifest(manifest)
    prior={s:[r for r in data['samples'] if r['split']==s] for s in ('train','validation','test')}
    # Retain exact rollback checkpoints before expanding the architecture.
    backup=WEIGHTS/'pre-v11'
    for name in ('working.pt','photo.pt'):
        source=WEIGHTS/name
        dest=backup/name
        if not source.is_file() or dest.exists():continue
        info=torch.load(source,map_location='cpu',weights_only=True)
        old='joint_hr_steps' not in info.get('weights',{})
        del info
        if old:
            backup.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix('.tmp')
            shutil.copyfile(source,temp);temp.replace(dest)
            print('Sauvegarde avant V11 : '+name,flush=True)
    resume_state={}
    # Preserve the last compact working checkpoint before expanding parameters.
    for name in ('working.pt','photo.pt','mesh9-calibrated.pt','mesh9-working.pt','mesh9.pt'):
        source=WEIGHTS/name;dest=WEIGHTS/'pre-v13'/name
        if source.is_file() and not dest.exists():
            old=torch.load(source,map_location='cpu',weights_only=True)
            compact=not any(k.startswith('expert.') for k in old.get('weights',{}));del old
            if compact:
                dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp');shutil.copyfile(source,tmp);tmp.replace(dest)
    # Preserve the last V14 Photo state before adding the detail retrieval branch.
    for name in ('working.pt','photo.pt'):
        source=WEIGHTS/name;dest=WEIGHTS/'pre-v15'/name
        if source.is_file() and not dest.exists():
            info=torch.load(source,map_location='cpu',weights_only=True)
            old=not any(k.startswith('appearance_transfer.') for k in info.get('weights',{}));del info
            if old:
                dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp');shutil.copyfile(source,tmp);tmp.replace(dest)
    model,cycle=load_photo(WEIGHTS/'working.pt',ds,device,resume_state=resume_state,expert=True)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4);run=0
    accepted_count=rejected_count=consecutive_rejections=0
    dashboard(force=True,reset=True,status='RUNNING',phase='STARTUP',cycle=cycle,accepted=0,rejected=0,consecutive_rejections=0,decision='PENDING')
    teacher_updates=resume_state.pop('teacher_updates',0)
    if restore_optim(model,opt,resume_state.pop('optimizer',None),allow_expansion=True):
        print(f'Etat optimiseur Photo restaure (cycle {cycle}).',flush=True)
    else:print(f'Optimiseur Photo initialise (poids du cycle {cycle} conserves).',flush=True)
    print(f'Photo V16 : {sum(p.numel() for p in model.parameters()):,} parametres ; volume 32³ ; decodeur natif 512 / raffinement 1024 / 2048.',flush=True)
    validation_cache=None
    turbo=AdaptiveBatch(device,max_batch=env_int('COLORSHIFT_PHOTO_BATCH',4,1,4),start=2)
    workers,depth=loader_settings()
    print(f'Turbo V16 : {workers} lecteurs CPU, file {depth}, lot Photo maximum {turbo.cap}.',flush=True)
    with Collector(a.budget) as collector, TeacherWorker() as teachers, PilotWorker() as pilot, CFVWorker() as cfv:
        while not a.cycles or run<a.cycles:
            if not wait_for_mobile_resume():
                print('ColorShift Mobile : arrêt demandé, poids sauvegardés conservés.',flush=True)
                return 130
            if shutil.disk_usage(WEIGHTS).free<MIN_FREE:dashboard(force=True,status='DISK_LOW',phase='FINISHED');return 2
            dashboard(sync=False,status='RUNNING',phase='CORPUS',cycle=cycle+1,batch=0,batches=0,wait_seconds=0,
                      collection_candidates_done=0,collection_candidates_total=0,collection_accepted=0,decision='PENDING')
            # Read only fully committed reference records. The CPU collector owns all writes.
            active_collection=collector.ensure()
            # Windows may briefly lock a file during the collector's atomic replacement.
            for attempt in range(5):
                try:
                    rows=valid_records(read_state());break
                except (OSError,ValueError):
                    if attempt==4:raise
                    time.sleep(.05)
            status='LOCAL_REHEARSAL'
            try:
                progress=json.loads(COLLECTION_STATUS.read_text(encoding='utf-8'))
                if progress.get('run_id')==os.environ.get('CS_WORKER_RUN_ID','') and active_collection:
                    status=progress.get('status','LOCAL_REHEARSAL')
            except (OSError,ValueError,AttributeError):pass
            print(f'Collecte CPU parallele : {status} ; {len(rows)} photos locales.',flush=True)
            if mobile_stop_requested():return 130
            pilot.observe_rows(rows);pilot.ensure();teachers.ensure();cfv.ensure()
            rows=attach_labels(rows,ANGLE_LABELS)
            if os.environ.get('COLORSHIFT_CFV_AUTO','1')!='0':rows=attach_cfv(rows,ROOT/'local'/'mobile')
            print(f"CFV : {sum(valid_index(r.get('cfv_angle')) for r in rows)} angles automatiques TRAIN.",flush=True)
            labelled_train=sum(angle(r) is not None and r['split']=='train' for r in rows)
            labelled_val=sum(angle(r) is not None and r['split']=='validation' for r in rows)
            print(f'Angles reels annotes : {labelled_train} TRAIN / {labelled_val} VALIDATION.',flush=True)
            cycle+=1;run+=1;rng=random.Random(731+cycle)
            hidden=exercises(rows,'train',731+cycle,20,False)
            visible=self_exercises(rows,'train',901+cycle,32,rotate=True,review_root=ROOT/'local'/'mobile'/'reviews')
            oriented=self_exercises([r for r in rows if valid_index(training_label(r))],'train',1101+cycle,24)
            # Oriented pool is separate from the broad rotating appearance pool.
            # Reserve a separate pool for real supervised angle targets.
            annotated=list({ex[1]['sha256']:ex for ex in oriented+visible+hidden if valid_index(training_label(ex[1]))}.values())
            rng.shuffle(annotated)
            annotated.sort(key=lambda ex:valid_index(ex[1].get('angle_index')),reverse=True)
            unknown=[ex for ex in visible if not valid_index(training_label(ex[1]))]
            print(f'Supervision reelle : {len(annotated)} exercices avec angle manuel, CFV ou indice de titre ; {len(unknown)} reconstructions sans angle.',flush=True)
            real_schedule=[]
            for k in range(max(len(annotated),len(unknown))):
                if k<len(annotated):real_schedule.append(annotated[k])
                if k<len(unknown):real_schedule.append(unknown[k])
            tr=real_schedule
            teachers.prioritize(real_schedule)
            val=exercises(rows,'validation',519,12,False)
            observed_val=self_exercises([r for r in rows if r.get('weak_mask_quality',{}).get('target_resolution',256)>=512],'validation',521,8)
            print(f'References coherentes : {len(hidden)} exercices reels multi-vues TRAIN / {len(val)} VALIDATION ; {len(visible)} reconstructions visibles.',flush=True)
            dashboard(dataset='COLORSHIFT_WEAK_REAL',photo_architecture='POSE_PROGRESSIVE_2048',focus='photo',stage='photo',cycle=cycle,phase='TRAINING',weak_photos=len(rows),weak_validation=sum(r['split']=='validation' for r in rows),weak_test=sum(r['split']=='test' for r in rows),weak_models=len({r['group'] for r in rows}),collection_status=status,collection_retry_seconds=0)
            # Compare on the same held-out exercises each cycle, independently of mesh.
            best_path=WEIGHTS/'photo.pt'
            previous=None;cached=False
            # Re-evaluate only if the validation inputs or retained checkpoint change.
            fingerprint=tuple((tuple((r['sha256'],r.get('weak_mask_sha256'),r.get('angle_index')) for r in refs),
                                target['sha256'],target.get('weak_mask_sha256'),target.get('angle_index'),held)
                               for refs,target,held in val)
            fingerprint=(fingerprint,tuple((ex[1]['sha256'],ex[1].get('weak_mask_sha256')) for ex in observed_val))
            if best_path.is_file():
                st=best_path.stat();key=(fingerprint,st.st_size,st.st_mtime_ns)
                if validation_cache is not None and validation_cache[0]==key:
                    previous=validation_cache[1];cached=True
                else:
                    dashboard(sync=False,phase='VALIDATION')
                    best,_=load_photo(best_path,ds,device,expert=True);previous=evaluate(best,manifest,prior['validation'],val,device,perceptual,observed_held=observed_val);del best
            model.train();tasks=prior['train'].copy();rng.shuffle(tasks)
            rich_root=WEIGHTS/'mesh-rich-v1';rich=cached_designs(rich_root);rng.shuffle(rich)
            # Four real exercises per calibrated exercise; at least 16 calibrated
            # steps per cycle to retain geometry and the nine camera conventions.
            real_pool_size=len(real_schedule)
            steps=64 if not tr else max(80,5*math.ceil(real_pool_size/4))
            workers,depth=loader_settings()
            real_index=0;skip_until=0
            planned=order_real_blocks(real_schedule,steps//5*4) if tr else []
            turbo_start=time.perf_counter();turbo_updates=turbo.updates;turbo_retries=turbo.oom_retries
            turbo.max_used=0;turbo.peak_bytes=0;synthetic_updates=0
            dashboard(sync=False,phase='TRAINING',batch=0,batches=steps,turbo_batch=0,turbo_workers=workers,turbo_prefetch=depth)
            with Prefetch(planned,lambda ex:real_tensors(ex,'cpu',True),workers=workers,depth=depth) as loader:
                for i in range(steps):
                    if i<skip_until:continue
                    opt.zero_grad(set_to_none=True)
                    hr_level=0;teacher_used=False;extra_native=False
                    if tr and i%5!=4:
                        ex=planned[real_index];key=observed_batch_key(ex)
                        n=1
                        if key is not None:
                            bound=min(turbo.limit(),depth,4-i%5,len(planned)-real_index)
                            while n<bound and observed_batch_key(planned[real_index+n])==key:n+=1
                        prepared=loader.take(n)
                        items=[(planned[real_index+j],prepared[j],rng.randrange(2**30)) for j in range(n)]
                        reports=turbo.run(items,opt,lambda part:backward_real_batch(model,part,device,perceptual),model.parameters())
                        for report in reports:
                            hr_level=report['hr_level']
                            if report['teacher']:teacher_updates+=1
                            if hr_level:model.hr_steps[:hr_level]+=1;model.joint_hr_steps[:hr_level]+=1
                        real_index+=n;skip_until=i+n
                        reported=sum(x['loss'] for x in reports)/n
                        print(f'Photo V16 | {i+n}/{steps} | {n} exercice(s) reel(s) | lot GPU max {turbo.max_used} | perte {reported:.4f}',flush=True)
                        dashboard(batch=i+n,batches=steps,train_loss=reported,collection_retry_seconds=0,turbo_batch=turbo.max_used,turbo_retries=turbo.oom_retries-turbo_retries)
                        del items,prepared,reports
                        continue
                    else:
                        torch.cuda.reset_peak_memory_stats(device)
                        synthetic_index=i//5 if tr else i
                        if rich and synthetic_index%4==0:
                            refs,poses,cam,target,occupancy=photo_exercise(rich_root,rich[(synthetic_index//4)%len(rich)],rng,device,unknown_refs=(synthetic_index%8==0))
                        else:
                            row=tasks[synthetic_index%len(tasks)]
                            refs,poses,cam,target=calibrated(manifest,row,rng,device,unknown_refs=(synthetic_index%2==0),extra_target=True)
                            import numpy as np
                            occupancy=torch.from_numpy(np.load(safe_path(manifest.parent,row['occupancy']),allow_pickle=False)).float()[None].to(device)
                        local_indices=(cam[0,:,None]-cameras(device)[None]).square().sum(-1).argmin(-1)
                        indices=torch.tensor([LABEL_VIEWS.index(VIEWS20[int(k)]) for k in local_indices],device=device)
                        logits=model.classify_angle(torch.stack([reference(t) for t in target]))
                        outputs,geom=model.forward_with_geometry(refs,cam,poses,occupancy)
                        pred=outputs[0]
                        loss=appearance(pred,target)+4*calibrated_geometry_loss(pred,target)+3*geom+.25*F.cross_entropy(logits,indices)+.5*photographic_loss(pred,target)+.8*paired_view_structure(pred,target);kind='volume + 3 angles calibres'
                        # Periodic camera-conditioned 512 path supervision from calibrated
                        # targets: compare only at their true resolution, never fabricated detail.
                        extra_native=synthetic_index%2==0
                    if not torch.isfinite(loss):raise ValueError('Nonfinite V5 loss')
                    loss.backward();reported=float(loss.detach())
                    if extra_native:
                        # Recompute after the first graph is released to bound memory.
                        high=model(refs,cam[:,:1],poses,resolution=512)[0]
                        down=F.interpolate(high,size=target.shape[-2:],mode='area')
                        native_loss=.5*appearance(down,target[:1])+.25*photographic_loss(down,target[:1])
                        if not torch.isfinite(native_loss):raise ValueError('Nonfinite native loss')
                        native_loss.backward();reported+=float(native_loss.detach());del high,native_loss
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();synthetic_updates+=1
                    turbo.peak_bytes=max(turbo.peak_bytes,torch.cuda.max_memory_allocated(device))
                    if teacher_used:teacher_updates+=1
                    if hr_level:
                        model.hr_steps[:hr_level]+=1;model.joint_hr_steps[:hr_level]+=1
                    print(f'Photo V16 | {i+1}/{steps} | {kind} | niveau HR {hr_level} | perte {reported:.4f}',flush=True)
                    dashboard(batch=i+1,batches=steps,train_loss=reported,collection_retry_seconds=0)
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            train_seconds=max(.001,time.perf_counter()-turbo_start)
            turbo_report=dict(turbo_photo_batch=turbo.max_used,turbo_photo_updates=turbo.updates-turbo_updates+synthetic_updates,turbo_photo_examples=steps,turbo_photo_seconds=train_seconds,turbo_examples_hour=steps*3600/train_seconds,turbo_oom_retries=turbo.oom_retries-turbo_retries,turbo_peak_mib=round(turbo.peak_bytes/1024**2),turbo_workers=workers,turbo_prefetch=depth)
            print(f"Turbo Photo : {steps} exercices en {train_seconds:.1f}s ; {turbo_report['turbo_examples_hour']:.0f}/h (hors validation).",flush=True)
            dashboard(phase='VALIDATION',turbo_examples_hour=turbo_report['turbo_examples_hour'],turbo_photo_updates=turbo_report['turbo_photo_updates'],turbo_peak_mib=turbo_report['turbo_peak_mib'])
            metrics=evaluate(model,manifest,prior['validation'],val,device,perceptual,observed_held=observed_val)
            metrics.update(turbo_report)
            metrics['teacher_updates']=teacher_updates
            metrics['rich_designs']=len(rich)
            checkpoint(WEIGHTS/'working.pt',model,ds,cycle,metrics,optim=opt)
            accepted=previous is None or (ready(metrics) and not ready(previous)) or (ready(metrics)==ready(previous) and objective(metrics)<objective(previous))
            if accepted:checkpoint(best_path,model,ds,cycle,metrics)
            accepted_count+=int(accepted)
            rejected_count+=int(not accepted)
            consecutive_rejections=0 if accepted else consecutive_rejections+1
            with (WEIGHTS/'quality-history.jsonl').open('a',encoding='utf-8') as history:
                history.write(json.dumps(dict(cycle=cycle,accepted=accepted,candidate=metrics,retained=metrics if accepted else previous),default=str)+'\n')
            dashboard(sync=False,accepted=accepted_count,rejected=rejected_count,consecutive_rejections=consecutive_rejections,decision='ACCEPTED' if accepted else 'REJECTED')
            if not accepted and best_path.is_file() and not cached:
                best,old_cycle=load_photo(best_path,ds,device,expert=True)
                checkpoint(best_path,best,ds,old_cycle,previous);del best
            if best_path.is_file():
                st=best_path.stat();validation_cache=((fingerprint,st.st_size,st.st_mtime_ns),metrics if accepted else previous)
            # Preview current candidate even if not promoted. Never send collapsed
            # views to geometry, including the diagnostic gallery.
            mesh=None
            retained_metrics=metrics if accepted else previous
            # Train on paired geometry even when generated photos are unqualified.
            # Keep this checkpoint separate from the production pipeline.
            mesh_budget=4 if ready(retained_metrics) else 8
            dashboard(sync=False,stage='mesh',focus='both',phase='TRAINING',batch=0,batches=mesh_budget)
            calibrated_mesh=practice_mesh(manifest,prior,WEIGHTS,ds,device,cycle,VERSION,budget=mesh_budget,
                progress=lambda i,n:dashboard(sync=False,stage='mesh',batch=i,batches=n),expert=True,teacher_rows=rows)
            print(f"3D calibree independante : {calibrated_mesh['steps']} exercices ; grille native 128 : {calibrated_mesh['fine_steps']} ; IoU fictive {calibrated_mesh['validation_iou']:.1%}.",flush=True)
            # Continue adapting the retained Photo checkpoint even if a later candidate is rejected.
            retained=model if accepted else None
            if ready(retained_metrics):
                if retained is None:retained,_=load_photo(best_path,ds,device,expert=True)
                photo_cycle=int(torch.load(best_path,map_location='cpu',weights_only=True)['cycle'])
                mesh=MeshV3(view_count=9,expert=True).to(device)
                mesh_path=WEIGHTS/'mesh9.pt'
                mesh_work=WEIGHTS/'mesh9-working.pt'
                resume=mesh_work if mesh_work.is_file() else mesh_path
                mesh_optimizers={}
                if not resume.is_file():
                    # Warm start from independently trained geometry, never promote it directly.
                    practice_path=WEIGHTS/'mesh9-calibrated.pt'
                    if practice_path.is_file():
                        warm=torch.load(practice_path,map_location='cpu',weights_only=True)
                        if warm.get('dataset')==ds and warm.get('version')==VERSION and warm.get('stage')=='mesh_calibrated':
                            mesh.load_compatible(warm['weights'])
                            mesh_optimizers={'calibrated':warm.get('optimizer')}
                        del warm
                if resume.is_file():
                    c=torch.load(resume,map_location='cpu',weights_only=True)
                    if c.get('dataset')==ds:
                        mesh.load_compatible(c['weights'])
                        mesh_optimizers=c.get('optimizers',{}) or {}
                    del c
                loader=DataLoader(Vehicles9(manifest,data['samples'],'train'),batch_size=1,shuffle=True)
                # Calibrated prior only: no unverified real target occupancy.
                dashboard(stage='mesh',focus='both',phase='TRAINING')
                mesh_opt=torch.optim.AdamW(mesh.parameters(),lr=1e-4)
                if restore_optim(mesh,mesh_opt,mesh_optimizers.pop('calibrated',None),allow_expansion=True):print('Etat optimiseur 3D calibre restaure.',flush=True)
                score(mesh,loader,'mesh','cuda',optim=mesh_opt)
                # Adapt only on generated batches passing the same per-vehicle gate.
                from cs_models import mesh_loss
                mesh.train();mopt=torch.optim.AdamW(mesh.parameters(),lr=5e-5);used=0
                if restore_optim(mesh,mopt,mesh_optimizers.pop('adaptation',None),allow_expansion=True):print('Etat optimiseur 3D adaptation restaure.',flush=True)
                for refs,poses,_,vox in loader:
                    views=all_views(retained,refs.to(device),poses.to(device),resolution=256)
                    if not view_quality(views[0])['passed']:continue
                    mopt.zero_grad(set_to_none=True);l=mesh_loss(mesh(views),vox.to(device));l.backward();mopt.step();used+=1
                # Measure generated-view geometry on untouched procedural validation.
                mesh.eval();values=[]
                with torch.no_grad():
                    for refs,poses,_,vox in DataLoader(Vehicles9(manifest,data['samples'],'validation'),batch_size=1):
                        v=all_views(retained,refs.to(device),poses.to(device),resolution=256)
                        if not view_quality(v[0])['passed']:continue
                        p=mesh(v).sigmoid().cpu()>.5;t=vox>.5
                        values.append(float((p&t).sum()/(p|t).sum().clamp_min(1)))
                candidate_mesh=dict(metrics_version=METRICS_VERSION,version=VERSION,dataset=ds,stage='mesh',origin='COLORSHIFT_RANDOM_INIT',weights=clone(mesh),photo_cycle=photo_cycle,validation_iou=sum(values)/len(values) if values else 0.)
                atomic_torch(mesh_work,{**candidate_mesh,'optimizers':{'calibrated':pack_optim(mesh,mesh_opt),'adaptation':pack_optim(mesh,mopt)}})
                del mesh_opt,mopt
                if used and len(values)>=4 and candidate_mesh['validation_iou']>=.60:
                    previous_mesh=torch.load(mesh_path,map_location='cpu',weights_only=True) if mesh_path.is_file() else {}
                    if previous_mesh.get('metrics_version')!=METRICS_VERSION or previous_mesh.get('photo_cycle')!=photo_cycle or candidate_mesh['validation_iou']>=previous_mesh.get('validation_iou',0):atomic_torch(mesh_path,candidate_mesh)
                    else:mesh.load_compatible(previous_mesh['weights'])
                else:mesh=None
                if retained is not model:
                    # Gallery shows the current photo candidate; a different retained
                    # photo cycle must not be presented as its matching reconstruction.
                    mesh=None
                del retained
            if calibrated_mesh is not None:save(WEIGHTS/'mesh-calibrated-report.json',calibrated_mesh)
            save(WEIGHTS/'report.json',dict(version=VERSION,cycle=cycle,metrics=metrics,accepted=accepted,photo_ready=ready(retained_metrics),candidate_photo_ready=ready(metrics),qualified=False))
            choice_path=ROOT/'local'/'mobile'/'preview-choice.json'
            result_path=ROOT/'local'/'mobile'/'preview-result.json'
            request=read_choice(choice_path)
            previous_choice=read_choice(result_path)
            ex,choice=choose_preview(rows,val,tr,request,previous_choice,cycle)
            caption='V16 · Cycle '+str(cycle)+' — '+('Candidat retenu' if accepted else 'Candidat non retenu')+' — '+('Validation globale Photo franchie' if ready(metrics) else 'Validation globale Photo NON FRANCHIE')+' — '+('3D en adaptation' if mesh is not None else '3D calibrée indépendante')+' — Aperçu de diagnostic, hors score global'
            if preview(model,mesh,ex,manifest,prior['validation'][0],device,caption):
                result_path.parent.mkdir(parents=True,exist_ok=True)
                save(result_path,{**choice,'cycle':cycle})

            dashboard(force=True,phase='CYCLE_DONE',stage='photo',decision='ACCEPTED' if accepted else 'REJECTED',validation_loss=objective(metrics),photo_heldout=metrics['heldout_loss'],photo_diversity=metrics['diversity'],photo_detail=metrics['detail'],photo_heldout_groups=metrics['heldout_groups'],photo_hr_2k_steps=metrics['hr_2k_steps'],photo_hr_val_count=metrics['hr_val_count'],photo_pose_accuracy=metrics['pose_accuracy'],photo_real_angle_count=metrics['real_angle_count'],photo_real_angle_accuracy=metrics['real_angle_accuracy'],photo_hr_loss=metrics['hr_loss'],photo_hr_baseline=metrics['hr_baseline'],photo_gate='PASSED' if ready(retained_metrics) else 'BLOCKED')
            print('Validation Photo V15 2K : '+str(metrics)+' | 3D '+('autorisee' if ready(retained_metrics) else 'bloquee'),flush=True)
            del mesh
            if a.cycles and run>=a.cycles:break
            # No mandatory idle time; optional --pause remains available.
            deadline=time.monotonic()+a.pause
            if a.pause:print(f'Prochain cycle dans {a.pause} s ; collecte {status}.',flush=True)
            while time.monotonic()<deadline:
                if mobile_stop_requested():
                    print('ColorShift Mobile : arrêt après sauvegarde.',flush=True)
                    return 130
                dashboard(sync=False,phase='BETWEEN_CYCLES',wait_seconds=max(0,math.ceil(deadline-time.monotonic())),
                          collection_retry_seconds=0)
                time.sleep(min(2,max(0,deadline-time.monotonic())))
    dashboard_update(force=True,status='COMPLETE',phase='FINISHED');return 0
if __name__=='__main__':raise SystemExit(main())
