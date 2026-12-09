"""Local inference using only ColorShift checkpoints produced by train_colorshift.py."""
import argparse,json,os,struct,time,traceback,gc
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from skimage.measure import marching_cubes
from cs_models import CSPhoto,CSReconstruction,VERSION,VIEWS,RECON_VIEWS,text_tokens,camera_features,sample_photo
from incidents import record,flush,classify
ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'local'/'cs-weights'
def active_weights():
    p=WEIGHTS/'active.json'
    if not p.is_file():return None
    folder=(WEIGHTS/json.loads(p.read_text(encoding='utf-8'))['folder']).resolve()
    if not folder.is_relative_to(WEIGHTS.resolve()) or not folder.is_dir():raise ValueError('Invalid active weights folder')
    return folder
def load_own(stage,device):
    p=active_weights()/(stage+'.pt')
    c=torch.load(p,map_location='cpu',weights_only=True)
    if c.get('architecture')!=VERSION or c.get('stage')!=stage or c.get('origin')!='COLORSHIFT_RANDOM_INIT':raise ValueError('Invalid ColorShift checkpoint')
    model=(CSPhoto() if stage=='photo' else CSReconstruction())
    model.load_state_dict(c['state_dict'],strict=True);model.eval().to(device)
    return model,c
def export_glb(path,vertices,faces):
    # Minimal standards-compliant, unsegmented gray draft; Y-up glTF coordinates.
    v=np.ascontiguousarray(vertices[:,[0,2,1]]*np.array([1,1,-1]),dtype='<f4')
    f=np.ascontiguousarray(faces.reshape(-1),dtype='<u4')
    blob=v.tobytes()+f.tobytes()
    data={'asset':{'version':'2.0','generator':'ColorShift original reconstruction'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0}],'meshes':[{'primitives':[{'attributes':{'POSITION':0},'indices':1,'material':0}]}],'materials':[{'name':'DraftNeutral','pbrMetallicRoughness':{'baseColorFactor':[.65,.65,.65,1],'metallicFactor':0,'roughnessFactor':.5}}],'buffers':[{'byteLength':len(blob)}],'bufferViews':[{'buffer':0,'byteOffset':0,'byteLength':v.nbytes,'target':34962},{'buffer':0,'byteOffset':v.nbytes,'byteLength':f.nbytes,'target':34963}],'accessors':[{'bufferView':0,'componentType':5126,'count':len(v),'type':'VEC3','min':v.min(0).tolist(),'max':v.max(0).tolist()},{'bufferView':1,'componentType':5125,'count':len(f),'type':'SCALAR'}]}
    j=json.dumps(data,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
    path.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(blob))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(blob),0x004e4942)+blob)
def main():
    p=argparse.ArgumentParser();p.add_argument('--vehicle',required=True);p.add_argument('--folder',type=Path,required=True);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    folder=active_weights()
    if folder is None or not all((folder/(s+'.pt')).is_file() for s in ('photo','mesh')):
        print('IA COLORSHIFT NON ENTRAINEES. Constituer le dataset autorise et lancer ENTRAINER.bat. Aucun moteur externe ne sera charge.',flush=True)
        return 3
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    out=a.folder/'generated'/time.strftime('%Y%m%d-%H%M%S');out.mkdir(parents=True,exist_ok=False)
    report={'vehicle_requested':a.vehicle,'status':'STARTED','release':'BLOCKED','identity_verified':False,'dimensions_verified':False,'wheel_pivots_verified':False,'materials_verified':False,'independent_views_verified':False,'source':'COLORSHIFT_OWN_WEIGHTS'}
    try:
        model,meta=load_own('photo','cuda');report['identity_seen_in_training']=a.vehicle.strip().casefold() in meta['train_names']
        report['photo_dataset_sha256']=meta['dataset_sha256']
        report['dataset_origin']=meta.get('dataset_origin','UNKNOWN')
        if report['dataset_origin']=='COLORSHIFT_SYNTHETIC' and not report['identity_seen_in_training']:
            print('Ce corpus ne contient que des vehicules fictifs. Identite demandee non apprise ; generation refusee pour eviter une fausse BMW.',flush=True)
            report['status']='IDENTITY_NOT_LEARNED';return 3
        tokens=text_tokens(a.vehicle)[None].to('cuda');views=[]
        for i,(az,el) in enumerate(VIEWS):
            image=sample_photo(model,tokens,camera_features(az,el)[None].to('cuda'),a.seed+i)[0].cpu()
            views.append(image)
            # Training uses premultiplied RGBA. PNG requires straight alpha.
            straight=image.clone()
            straight[:3]=torch.where(straight[3:4]>1e-4,straight[:3]/straight[3:4].clamp_min(1e-4),torch.zeros_like(straight[:3]))
            rgba=(straight.permute(1,2,0).clamp(0,1).numpy()*255).astype('uint8')
            Image.fromarray(rgba,'RGBA').save(out/f'{i:02d}.png')
            print(f'ColorShift Photo {i+1}/24',flush=True)
        del model,meta,tokens;gc.collect();torch.cuda.empty_cache()
        model,meta=load_own('mesh','cuda')
        if meta['dataset_sha256']!=report['photo_dataset_sha256']:raise ValueError('Checkpoints trained on different dataset manifests')
        batch=torch.stack([views[i] for i in RECON_VIEWS])
        with torch.inference_mode():vox=model((batch[None]*2-1).to('cuda')).sigmoid()[0].cpu().numpy()
        np.save(out/'occupancy-probabilities.npy',vox)
        if not vox.min()<.5<vox.max():raise ValueError('No surface at fixed occupancy threshold')
        verts,faces,_,_=marching_cubes(np.pad(vox,1),level=.5,gradient_direction='descent')
        export_glb(out/'draft.glb',(verts-1)/(vox.shape[0]-1)-.5,faces)
        import subprocess
        subprocess.run(['node',str(ROOT/'scripts/validate.cjs'),str(out/'draft.glb')],check=True)
        report.update(status='GENERATED_DRAFT',triangles=len(faces),glb_bytes=(out/'draft.glb').stat().st_size)
        print('Brouillon ColorShift non qualifie : '+str(out),flush=True)
        return 2
    except Exception as e:
        traceback.print_exc();record('worker',classify(e));report['status']='GENERATION_FAILED';return 1
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');flush()
if __name__=='__main__':raise SystemExit(main())
