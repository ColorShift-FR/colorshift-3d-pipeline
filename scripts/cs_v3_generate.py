"""Use exact reviewed render sets first; own V3 image-conditioned predictions otherwise."""
import argparse,json,time,subprocess,os,shutil
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from cs_v3_models import VERSION,VIEWS20,INDICES,PhotoV3,MeshV3,all_views
from cs_v3_catalog import build,search,MANIFEST,normalize
from cs_v3_train import WEIGHTS,ref_tensor
from cs_dataset import load_manifest,safe_path,digest,image_tensor
from generate_vehicle import export_glb
from skimage.measure import marching_cubes
ROOT=Path(__file__).resolve().parents[1]
def pair():
    p=WEIGHTS/'active.json'
    if not p.is_file():return None
    d=json.loads(p.read_text(encoding='utf-8'));folder=(WEIGHTS/d['folder']).resolve()
    if not folder.is_relative_to(WEIGHTS.resolve()) or not MANIFEST.is_file() or digest(MANIFEST)!=d['dataset']:return None
    if not all((folder/(s+'.pt')).is_file() for s in ('photo','mesh')):return None
    return folder,d['dataset']
def load_model(folder,ds,stage,device):
    c=torch.load(folder/(stage+'.pt'),map_location='cpu',weights_only=True)
    if c.get('version')!=VERSION or c.get('dataset')!=ds or c.get('stage')!=stage or c.get('origin')!='COLORSHIFT_RANDOM_INIT':raise ValueError('Incompatible V3 weights')
    model=PhotoV3() if stage=='photo' else MeshV3()
    model.load_state_dict(c['weights']);return model.eval().to(device)
def save_view(path,t):
    t=(t.cpu()+1)/2;alpha=t[3:4].clamp(0,1)
    rgb=torch.where(alpha>1e-4,t[:3]/alpha.clamp_min(1e-4),torch.zeros_like(t[:3]))
    im=torch.cat([rgb.clamp(0,1),alpha],0)
    Image.fromarray((im.permute(1,2,0).numpy()*255).round().astype('uint8'),'RGBA').save(path)
def exact_row(name):
    if not MANIFEST.is_file():return None
    try:data=load_manifest(MANIFEST)
    except ValueError:return None
    rows=[r for r in data['samples'] if r.get('identity_verified') is not False and normalize(r['name'])==normalize(name)]
    return rows[0] if len(rows)==1 else None
def check_views(views):
    # Minimum structural checks only; these do NOT verify identity or photorealism.
    if views.shape!=(20,4,128,128) or not torch.isfinite(views).all():return False
    masks=(views[:,3]+1)/2>.5
    if not bool(((masks.float().mean((1,2))>.035)&(masks.float().mean((1,2))<.85)).all()):return False
    if bool(masks[:,0,:].any() or masks[:,-1,:].any() or masks[:,:,0].any() or masks[:,:,-1].any()):return False
    if torch.mean(torch.abs(views[0]-views[3])).item()<.006:return False
    return True
def main():
    p=argparse.ArgumentParser();p.add_argument('--vehicle',required=True);p.add_argument('--folder',type=Path,required=True);p.add_argument('--reference',type=Path,action='append',default=[]);p.add_argument('--interactive',action='store_true');p.add_argument('--render-resolution',type=int,default=1024);a=p.parse_args()
    if len(a.reference)>2 or not 128<=a.render_resolution<=2048:raise ValueError('Invalid reference count or resolution')
    build();refs,suggestions=search(a.vehicle);row=exact_row(a.vehicle) if not a.reference else None
    active=pair()
    out=a.folder/'generated'/(time.strftime('%Y%m%d-%H%M%S')+'-v3');out.mkdir(parents=True,exist_ok=False)
    report=dict(version=VERSION,vehicle_requested=a.vehicle,status='STARTED',release='BLOCKED',qualified=False,identity_verified=False,dimensions_verified=False,views=[list(v) for v in VIEWS20])
    request=a.folder/'request.json'
    if request.is_file():
        identity=json.loads(request.read_text(encoding='utf-8')).get('vehiclesdb')
        if identity:
            report['vehiclesdb']=identity
            print(identity['attribution']['text']+' — '+identity['attribution']['url'],flush=True)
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
            views=torch.stack([image_tensor(out/f'{i:02d}.png') for i in range(20)])
        else:
            paths=list(a.reference)
            if not paths:
                # Prefer actual approved photographs; never quietly substitute a similar model.
                paths=[Path(r['path']) for r in refs if r['source']=='approved_photo'][:2]
                if not paths:paths=[Path(r['path']) for r in refs][:2]
            if not paths and a.interactive:
                from intake_bmw import ask_file
                for i in range(2):
                    path=ask_file(f'Photo de reference {i+1} du vehicule exact (annuler si aucune)',[('Images','*.jpg *.jpeg *.png *.webp')])
                    if not path:break
                    paths.append(Path(path))
                if paths and input('Droits de ces images pour cet usage confirmes ? OUI : ').strip().upper()!='OUI':paths=[]
            if not paths:
                print('Reference exacte absente. Fournir une ou deux photos. Suggestions non utilisees : '+', '.join(suggestions),flush=True)
                return finish(3,'REFERENCE_REQUIRED')
            if active is None:
                print('Poids V3 non disponibles. Lancer ENTRAINER.bat apres preparation des donnees.',flush=True)
                return finish(3,'V3_TRAINING_REQUIRED')
            if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
            folder,ds=active;model=load_model(folder,ds,'photo','cuda')
            inputs=torch.stack([ref_tensor(p) for p in paths])[None].to('cuda')
            views=all_views(model,inputs)[0].cpu()
            del model,inputs;torch.cuda.empty_cache()
            for i,t in enumerate(views):save_view(out/f'{i:02d}.png',t)
            report['photo_source']='COLORSHIFT_OWN_REFERENCE_CONDITIONED';report['reference_count']=len(paths)
        report['native_resolution']=list(Image.open(out/'00.png').size)
        report['structural_gate_passed']=check_views(views)
        if not report['structural_gate_passed']:
            print('20 vues conservees pour diagnostic ; reconstruction bloquee (controle structurel).',flush=True)
            return finish(2,'PHOTO_DRAFT_REJECTED')
        if active is None:
            print('20 vues disponibles ; poids 3D V3 non entraines.',flush=True)
            return finish(3,'PHOTO_READY_MESH_REQUIRED')
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        folder,ds=active;model=load_model(folder,ds,'mesh','cuda')
        with torch.inference_mode():vox=model(views[None].to('cuda')).sigmoid()[0].cpu().numpy()
        np.save(out/'occupancy-probabilities.npy',vox)
        if not vox.min()<.5<vox.max():return finish(2,'MESH_DRAFT_REJECTED')
        verts,faces,_,_=marching_cubes(np.pad(vox,1),level=.5,gradient_direction='descent')
        export_glb(out/'draft.glb',(verts-1)/(vox.shape[0]-1)-.5,faces)
        subprocess.run(['node',str(ROOT/'scripts/validate.cjs'),str(out/'draft.glb')],check=True)
        report['triangles']=len(faces)
        print('20 vues et brouillon GLB non qualifie : '+str(out),flush=True)
        return finish(2,'GENERATED_DRAFT')
    except Exception as e:
        report['error_type']=type(e).__name__;finish(1,'FAILED');raise
if __name__=='__main__':raise SystemExit(main())
