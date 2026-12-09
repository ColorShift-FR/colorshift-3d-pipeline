"""Incremental, isolated real-photo observation. No fabricated camera poses or geometry."""
import hashlib,json,random
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from torch.utils.data import Dataset,DataLoader
from cs_models import VERSION,IMAGE_SIZE,CSPhoto,text_tokens,photo_loss
from cs_reference_download import CONFIG,ROOT,load_catalog,license_id,sha
from train_colorshift import atomic_torch

def reference_rows(root):
    data=load_catalog(root);rows=[];ids=set();hashes=set();groups={}
    excluded=root/'excluded.txt'
    blocked={s.strip() for s in excluded.read_text(encoding='utf-8-sig').splitlines() if s.strip()} if excluded.exists() else set()
    for r in data['photos']:
        if r.get('id') in blocked:continue
        if not all(isinstance(r.get(k),str) and r[k].strip() for k in ('id','name','group','split','file','sha256','author','license_url','source_page')):continue
        if r['split'] not in ('train','validation','test') or license_id(r['license_url'])!=r.get('license'):continue
        if r.get('camera')!='UNKNOWN' or r.get('identity_status')!='CATEGORY_LABEL_UNVERIFIED':continue
        if r['id'] in ids or r['sha256'] in hashes:continue
        group=r['group'].casefold()
        if group in groups and groups[group]!=r['split']:raise ValueError('Reference group leakage')
        p=(root/r['file']).resolve()
        if not p.is_relative_to(root.resolve()) or not p.is_file() or sha(p)!=r['sha256']:continue
        ids.add(r['id']);hashes.add(r['sha256']);groups[group]=r['split'];rows.append(r)
    return rows

class RealPhotos(Dataset):
    def __init__(self,root,rows):self.root=root;self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        with Image.open(self.root/row['file']) as im:
            # Unknown real camera and background; keep full scene, not a falsely calibrated RGBA car.
            im=ImageOps.exif_transpose(im).convert('RGB')
            im=ImageOps.pad(im,(IMAGE_SIZE,IMAGE_SIZE),method=Image.Resampling.LANCZOS,color=(127,127,127)).convert('RGBA')
            a=np.asarray(im,dtype=np.float32)/255
        return torch.from_numpy(a.transpose(2,0,1).copy())*2-1,text_tokens(row['name']),torch.zeros(4,dtype=torch.float32)

@torch.inference_mode()
def measure(model,loader,device):
    model.eval();total=0.;n=0
    # Stable random diffusion noise for comparable candidate losses.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=='cuda' else []):
        torch.manual_seed(74123)
        for batch in loader:
            batch=[v.to(device) for v in batch];loss=photo_loss(model,*batch)
            if not torch.isfinite(loss):raise ValueError('Nonfinite observation loss')
            total+=float(loss)*len(batch[0]);n+=len(batch[0])
    if not n:raise ValueError('Empty reference validation')
    return total/n

def observe_once(base_folder,device='cuda',limit=32,batch=2):
    if not CONFIG.is_file():return 'NO_LIBRARY'
    config=json.loads(CONFIG.read_text(encoding='utf-8'))
    if config.get('schema')!=1 or config.get('approved_for_observation') is not True:return 'NOT_APPROVED'
    root=Path(config['root']).resolve()
    if not root.is_dir():
        print('References : dossier indisponible, poursuite synthetique.',flush=True);return 'LIBRARY_UNAVAILABLE'
    rows=reference_rows(root)
    # New license classes must never inherit an old approval. Newly downloaded files require review.
    approved=config.get('approved_files')
    rows=[r for r in rows if (not r['license'].startswith('CC-BY-SA-') or config.get('allow_sharealike') is True) and (approved is None or r['id']+':'+r['sha256'] in approved)]
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    if not train or not val:
        print('References : corpus train/validation insuffisant.',flush=True);return 'WAITING_FOR_DATA'
    folder=ROOT/'local'/'reference-observation';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'observation.pt';model=CSPhoto()
    key=hashlib.sha256(str(root).encode()).hexdigest()
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state.get('architecture')!=VERSION or state.get('library_key')!=key:raise ValueError('Different observation library; preserve existing checkpoint before switching')
        # Refuse continued training if previously used reference files have been removed/excluded/altered.
        valid={r['id']+':'+r['sha256'] for r in rows}
        if not set(state['seen'])<=valid:raise ValueError('Previously observed photos changed or excluded; isolated checkpoint requires reset')
        model.load_state_dict(state['state_dict'],strict=True)
    else:
        c=torch.load(base_folder/'photo.pt',map_location='cpu',weights_only=True)
        if c.get('architecture')!=VERSION or c.get('origin')!='COLORSHIFT_RANDOM_INIT' or c.get('stage')!='photo':raise ValueError('Invalid ColorShift base weights')
        model.load_state_dict(c['state_dict'],strict=True)
        state={'architecture':VERSION,'library_key':key,'seen':[],'history':[],'validation_ids':[r['id']+':'+r['sha256'] for r in sorted(val,key=lambda r:r['id'])[:32]],'qualified':False}
    key_for=lambda r:r['id']+':'+r['sha256']
    seen=set(state['seen'])
    # Round-robin across vehicle groups to avoid learning only one car first.
    pools={}
    for r in sorted(train,key=lambda r:r['id']):
        if key_for(r) not in seen:pools.setdefault(r['group'],[]).append(r)
    new=[]
    while pools and len(new)<limit:
        for group in list(pools):
            if len(new)>=limit:break
            new.append(pools[group].pop(0))
            if not pools[group]:del pools[group]
    if not new:return 'NO_NEW_PHOTOS'
    val_lookup={key_for(r):r for r in val}
    if not all(k in val_lookup for k in state['validation_ids']):raise ValueError('Fixed observation validation changed')
    chosen_val=[val_lookup[k] for k in state['validation_ids']]
    replay=[r for r in train if key_for(r) in seen]
    random.Random(len(seen)+42).shuffle(replay)
    train_loader=DataLoader(RealPhotos(root,new+replay[:limit]),batch_size=batch,shuffle=True,num_workers=0)
    val_loader=DataLoader(RealPhotos(root,chosen_val),batch_size=batch,shuffle=False,num_workers=0)
    model.to(device);before=measure(model,val_loader,device);model.train()
    original={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    opt=torch.optim.AdamW(model.parameters(),lr=5e-5)
    for data in train_loader:
        opt.zero_grad(set_to_none=True);loss=photo_loss(model,*[x.to(device) for x in data])
        if not torch.isfinite(loss):raise ValueError('Nonfinite reference training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
    after=measure(model,val_loader,device);accepted=after<before-1e-5
    state['state_dict']={k:v.detach().cpu().clone() for k,v in model.state_dict().items()} if accepted else original
    state['seen']=sorted(seen|{key_for(r) for r in new})
    state['history'].append({'new_photos':len(new),'replay':min(len(replay),limit),'before_loss':before,'candidate_loss':after,'accepted':accepted})
    atomic_torch(path,state)
    print(f"OBSERVATION PHOTO : {len(state['seen'])}/{len(train)} images examinees | perte {before:.6f} -> {after:.6f} | "+('ACCEPTE' if accepted else 'REJETE'),flush=True)
    print('Poids observation isoles : pas de promotion vers IA multivue ni 3D.',flush=True)
    return 'MORE_PHOTOS' if len(state['seen'])<len(train) else 'ALL_SEEN'
