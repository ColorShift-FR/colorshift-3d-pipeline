"""V5 photo-first generation; independent photo and matching mesh checkpoints."""
import argparse,json,time,subprocess,os,shutil
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from cs_v4_models import MeshV3,PRIMARY,pose_features,MAX_REFS
from photo.views9 import VIEWS9 as VIEWS20,INDICES9 as INDICES
from photo.network_v5 import VERSION,PhotoV5,all_views9 as all_views,iter_2k9 as iter_2k
from photo.losses_v5 import view_quality9 as view_quality
from photo.data_v5 import rgba,reference
from photo.output_image import BACKGROUND,save_photo_pair,flatten_image
from cs_v5_train import WEIGHTS,MODE,METRICS_VERSION,ready
from cs_v3_catalog import build,search,MANIFEST,normalize
from cs_v4_train import ref_tensor
from cs_dataset import load_manifest,safe_path,digest,image_tensor
from generate_vehicle import export_glb
from skimage.measure import marching_cubes
from cs_v4_quality import check_consistency
ROOT=Path(__file__).resolve().parents[1]
def pair():
    prior=ROOT/'local'/'v4-auto'/'prior-60'/'dataset.json'
    if not prior.is_file() or not (WEIGHTS/'photo.pt').is_file():return None
    ds=digest(prior)
    c=torch.load(WEIGHTS/'photo.pt',map_location='cpu',weights_only=True)
    if c.get('version')!=VERSION or c.get('dataset')!=ds or c.get('training_mode')!=MODE or c.get('metrics',{}).get('metrics_version')!=METRICS_VERSION:return None
    return WEIGHTS,ds
def load_model(folder,ds,stage,device):
    c=torch.load(folder/('mesh9.pt' if stage=='mesh' else stage+'.pt'),map_location='cpu',weights_only=True)
    if c.get('version')!=VERSION or c.get('dataset')!=ds or c.get('stage')!=stage or c.get('origin')!='COLORSHIFT_RANDOM_INIT':raise ValueError('Incompatible V5 weights')
    expert=any(k.startswith('expert.') for k in c['weights'])
    model=PhotoV5(expert=expert) if stage=='photo' else MeshV3(view_count=9,expert=expert)
    if stage=='photo':model.load_compatible(c['weights'])
    else:model.load_state_dict(c['weights'])
    return model.eval().to(device)
def prepared_inputs(paths):
    # Match the neutral foreground used during V5 training.
    from cs_random_references import TrainingFilter
    detector=TrainingFilter()
    result=[]
    for path in paths:
        ok,reason,_=detector.inspect([path])[0]
        if not ok:
            print('Reference inutilisable : '+reason,flush=True)
            return None
        image,_=detector.results.pop(str(path))
        a=np.array(image.convert('RGBA'),dtype=np.float32)/255
        a[:,:,:3]*=a[:,:,3:4]
        result.append(reference(torch.nn.functional.interpolate((torch.from_numpy(a.transpose(2,0,1).copy())*2-1)[None],size=(512,512),mode='bilinear',align_corners=False,antialias=True)[0]))
    del detector;torch.cuda.empty_cache()
    return torch.stack(result)[None]
def save_view(path,t):
    save_photo_pair(path,t)
def exact_row(name):
    if not MANIFEST.is_file():return None
    try:data=load_manifest(MANIFEST)
    except ValueError:return None
    rows=[r for r in data['samples'] if r.get('identity_verified') is not False and normalize(r['name'])==normalize(name)]
    return rows[0] if len(rows)==1 else None
def check_views(views):
    # Minimum structural checks only; these do NOT verify identity or photorealism.
    if views.ndim!=4 or views.shape[:2]!=(9,4) or not torch.isfinite(views).all():return False
    masks=(views[:,3]+1)/2>.5
    if not bool(((masks.float().mean((1,2))>.035)&(masks.float().mean((1,2))<.85)).all()):return False
    if bool(masks[:,0,:].any() or masks[:,-1,:].any() or masks[:,:,0].any() or masks[:,:,-1].any()):return False
    if torch.mean(torch.abs(views[0]-views[4])).item()<.006:return False
    return True
def main():
    p=argparse.ArgumentParser();p.add_argument('--vehicle',required=True);p.add_argument('--folder',type=Path,required=True);p.add_argument('--reference',type=Path,action='append',default=[]);p.add_argument('--interactive',action='store_true');p.add_argument('--carimages',action='store_true');p.add_argument('--render-exact',action='store_true');p.add_argument('--render-resolution',type=int,default=1024);a=p.parse_args()
    if len(a.reference) not in (0,2,4) or not 128<=a.render_resolution<=2048:raise ValueError('Invalid reference count or resolution')
    build(include_scans=False);refs,suggestions=search(a.vehicle);row=exact_row(a.vehicle) if a.render_exact and not a.reference else None
    active=pair()
    out=a.folder/'generated'/(time.strftime('%Y%m%d-%H%M%S')+'-v6-2k');out.mkdir(parents=True,exist_ok=False)
    report=dict(version=VERSION,vehicle_requested=a.vehicle,status='STARTED',release='BLOCKED',qualified=False,identity_verified=False,dimensions_verified=False,views=[list(v) for v in VIEWS20])
    if active is not None:
        c=torch.load(active[0]/'photo.pt',map_location='cpu',weights_only=True)
        report['training_mode']=MODE
        report['photo_cycle']=c['cycle'];report['photo_validation']=c['metrics']
        del c
    def finish(code,status):
        report['status']=status
        (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        return code
    try:
        if row:
            blend=MANIFEST.parent/row['id']/'normalized.blend'
            if blend.is_file():
                cams=out/'fixed-cameras.json';cams.write_text(json.dumps({'views':VIEWS20,'center':[0,0,0],'radius':2,'ortho_scale':1.12}),encoding='utf-8')
                env={**os.environ,'CS_CAMERAS':str(cams),'CS_RESOLUTION':str(a.render_resolution),'CS_SAMPLES':'64'}
                subprocess.run(['blender','--disable-autoexec','-b',str(blend),'--python-exit-code','1','-P',str(ROOT/'scripts/render.py'),'--',str(out)],env=env,check=True)
            else:
                for i,j in enumerate(INDICES):shutil.copyfile(safe_path(MANIFEST.parent,row['images'][j]),out/f'{i:02d}.png')
            report['photo_source']='EXACT_REVIEWED_GEOMETRY_RENDER';report['reference_identity']='EXACT_CATALOG_MATCH'
            views=torch.stack([image_tensor(out/f'{i:02d}.png') for i in range(9)])
            raw=out/'rgba';raw.mkdir(exist_ok=True)
            for i in range(9):
                path=out/f'{i:02d}.png'
                shutil.copyfile(path,raw/path.name)
                with Image.open(raw/path.name) as im:flatten_image(im).save(path)
        else:
            paths=list(a.reference)
            input_poses=[pose_features(p) for p in PRIMARY[:len(paths)]]
            online=[]
            if active is None:
                print('Poids Photo V5 non disponibles. Lancer ENTRAINER.bat (collecte automatique, sans 3DRealCar).',flush=True)
                return finish(3,'V5_TRAINING_REQUIRED')
            if a.interactive and not paths:
                from intake_bmw import ask_file
                choice=input('Photos client [2 = avant/arriere, 4 = avant/arriere/gauche/droite, 0 = base gratuite] : ').strip()
                if choice not in ('0','2','4'):return finish(3,'REFERENCE_REQUIRED')
                if choice!='0':
                    labels=('avant','arriere','gauche','droite')
                    for i in range(int(choice)):
                        path=ask_file('Photo '+labels[i]+' du vehicule exact',[('Images','*.jpg *.jpeg *.png *.webp')])
                        if not path:return finish(3,'REFERENCE_REQUIRED')
                        paths.append(Path(path))
                    if input('Droits de ces images pour cet usage confirmes ? OUI : ').strip().upper()!='OUI':return finish(3,'REFERENCE_REQUIRED')
                    input_poses=[pose_features(p) for p in PRIMARY[:len(paths)]]
            use_online=a.carimages or (a.interactive and (not paths or input('Ajouter des references CarImages gratuites ? OUI : ').strip().upper()=='OUI'))
            if use_online:
                from cs_carimages import collect_for
                try:online=collect_for(a.vehicle,min(4,MAX_REFS-len(paths)))
                except (OSError,ValueError,RuntimeError) as e:
                    print('CarImages indisponible : '+type(e).__name__,flush=True)
                    online=[]
            if not paths:
                local_paths=[Path(r['path']) for r in refs if r['source']=='approved_photo'][:4]
                if not online and local_paths:
                    print('References locales trouvees ; angle inconnu.')
                    if a.interactive and input('Confirmer que ces references locales correspondent a la variante exacte ? OUI : ').strip().upper()=='OUI':
                        paths=local_paths
                        input_poses=[pose_features(None) for _ in paths]
                if not paths:
                    paths=[Path(r['path']) for r in online]
                    input_poses=[pose_features(None) for _ in paths]
                    online_primary=True
                else:online_primary=False
            else:online_primary=False
            if len(paths)<2:
                print('Au moins deux references confirmees requises. Aucune photo d un autre modele ne sera substituee.',flush=True)
                return finish(3,'REFERENCE_REQUIRED')
            primary_count=len(paths)
            if not online_primary:
                paths.extend(Path(r['path']) for r in online)
                input_poses.extend(pose_features(None,False) for _ in online)
            if len(paths)>MAX_REFS:raise ValueError('Too many references')
            if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
            inputs=prepared_inputs(paths)
            if inputs is None:return finish(3,'REFERENCE_PREPARATION_REJECTED')
            inputs=inputs.to('cuda')
            folder,ds=active;model=load_model(folder,ds,'photo','cuda')
            refposes=torch.stack(input_poses)[None].to('cuda')
            bases=[];actual=[]
            trained_2k=int(model.hr_steps[2])>0
            report['hr_training_steps']=model.hr_steps.cpu().tolist()
            if trained_2k:
                for i,high,base in iter_2k(model,inputs,refposes):
                    save_view(out/f'{i:02d}.png',high)
                    bases.append(base)
                    actual.append(torch.nn.functional.interpolate(high[None],size=(256,256),mode='area')[0])
                    del high
                    print(f'Photo 2K : {i+1}/9',flush=True)
                views=torch.stack(bases)
                report['photo_2k_quality']=view_quality(torch.stack(actual))
            else:
                views=all_views(model,inputs,refposes,chunk=1,resolution=512 if model.native_head is not None else 256)[0].cpu()
                for i,t in enumerate(views):save_view(out/f'{i:02d}.png',t)
            report['learned_2k_output']=trained_2k
            report['primary_reference_count']=primary_count
            report['carimages_references']=[{k:r['meta'].get(k) for k in ('id','group','license','license_url','author','source_page','credit','attribution','sha256','catalog_url','manifest_doi','provider','provider_reference')} for r in online]
            if online:
                for r in online:print('Reference : '+r['meta']['author']+' | '+r['meta']['license']+' | '+r['meta']['source_page'],flush=True)
            del model,inputs;torch.cuda.empty_cache()
            report['photo_source']='COLORSHIFT_OWN_REFERENCE_CONDITIONED';report['reference_count']=len(paths)
        with Image.open(out/'00.png') as im:report['native_resolution']=list(im.size)
        report['photo_background_rgb']=list(BACKGROUND)
        report['photo_format']='RGB'
        report['geometry_view_directory']='rgba'
        report['photo_quality']=view_quality(views)
        report['structural_gate_passed']=check_views(views) and (bool(row) or (report['photo_quality']['passed'] and report.get('photo_2k_quality',{}).get('passed',False)))
        if not report['structural_gate_passed']:
            print('9 vues conservees pour diagnostic ; reconstruction bloquee (controle structurel).',flush=True)
            return finish(2,'PHOTO_DRAFT_REJECTED')
        if active is None:
            print('9 vues disponibles ; poids 3D V4 non entraines.',flush=True)
            return finish(3,'PHOTO_READY_MESH_REQUIRED')
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        folder,ds=active
        if not ready(report['photo_validation']) or not (folder/'mesh9.pt').is_file():
            print('9 photos conservees ; validation Photo globale ou poids 3D insuffisants.',flush=True)
            return finish(3,'PHOTO_READY_MESH_REQUIRED')
        mesh_info=torch.load(folder/'mesh9.pt',map_location='cpu',weights_only=True)
        if mesh_info.get('metrics_version')!=METRICS_VERSION or mesh_info.get('photo_cycle')!=report['photo_cycle']:
            print('3D suspendue : poids non adaptes a cette version Photo.',flush=True)
            return finish(3,'MESH_ADAPTATION_REQUIRED')
        del mesh_info
        model=load_model(folder,ds,'mesh','cuda')
        with torch.inference_mode():vox=model(views[None].to('cuda')).sigmoid()[0].cpu().numpy()
        np.save(out/'occupancy-probabilities.npy',vox)
        if not vox.min()<.5<vox.max():return finish(2,'MESH_DRAFT_REJECTED')
        consistency=check_consistency(vox,views.cpu().numpy(),camera_views=VIEWS20)
        report['mesh_view_consistency']=consistency
        if not consistency['passed']:
            print('Reconstruction rejetee : incoherence des silhouettes 3D / 9 vues. Images conservees.',flush=True)
            return finish(2,'MESH_CONSISTENCY_REJECTED')
        verts,faces,_,_=marching_cubes(np.pad(vox,1),level=.5,gradient_direction='descent')
        export_glb(out/'draft.glb',(verts-1)/(vox.shape[0]-1)-.5,faces)
        subprocess.run(['node',str(ROOT/'scripts/validate.cjs'),str(out/'draft.glb')],check=True)
        report['triangles']=len(faces)
        print('9 vues et brouillon GLB non qualifie : '+str(out),flush=True)
        return finish(2,'GENERATED_DRAFT')
    except Exception as e:
        report['error_type']=type(e).__name__;finish(1,'FAILED');raise
if __name__=='__main__':raise SystemExit(main())
