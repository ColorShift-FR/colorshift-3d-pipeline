"""Incremental, isolated real-photo observation. No fabricated camera poses or geometry."""
import hashlib,json,random,traceback
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw
import torch
from torch.utils.data import Dataset,DataLoader
from cs_models import VERSION,IMAGE_SIZE,CSPhoto,text_tokens,photo_loss,sample_photo
from cs_reference_download import CONFIG,ROOT,verified_catalog_rows
from train_colorshift import atomic_torch
from cs_training_dashboard import update as dashboard

def reference_rows(root):
    return verified_catalog_rows(root)[0]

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

def row_key(row):return row['id']+':'+row['sha256']

def balanced_rows(rows,limit,seed):
    """Sample across distinct model groups; all inputs must already be approved train rows."""
    rng=random.Random(seed);pools={}
    for row in sorted(rows,key=row_key):pools.setdefault(row['group'],[]).append(row)
    groups=sorted(pools);rng.shuffle(groups)
    for group in groups:rng.shuffle(pools[group])
    chosen=[]
    while groups and len(chosen)<limit:
        for group in list(groups):
            if len(chosen)>=limit:break
            chosen.append(pools[group].pop())
            if not pools[group]:groups.remove(group)
    return chosen

def observation_batch(rows,seen,limit,attempt):
    unseen=[r for r in rows if row_key(r) not in seen]
    old=[r for r in rows if row_key(r) in seen]
    new=balanced_rows(unseen,limit,42000+attempt)
    replay=balanced_rows(old,limit,52000+attempt)
    # Once every new photo has been examined, continue rehearsing approved references.
    # No held-out validation or test photo is supplied to the optimizer.
    return new,replay

@torch.inference_mode()
def preview(model,train,folder,device):
    """Samples from noise with unknown camera, never loads reference pixels for output."""
    selected=balanced_rows(train,4,2701)
    if not selected:return
    cell=256;canvas=Image.new('RGB',(cell*2,(cell+42)*2),(235,235,235));draw=ImageDraw.Draw(canvas)
    model.eval()
    for i,r in enumerate(selected):
        out=sample_photo(model,text_tokens(r['name'])[None].to(device),torch.zeros((1,4),device=device),seed=8011+i,steps=40)[0]
        rgb=(out[:3].permute(1,2,0).clamp(0,1).cpu().numpy()*255).round().astype(np.uint8)
        x=(i%2)*cell;y=(i//2)*(cell+42)
        canvas.paste(Image.fromarray(rgb,'RGB').resize((cell,cell),Image.Resampling.BICUBIC),(x,y))
        draw.text((x+4,y+cell+4),str(r['name'])[:32],fill=(20,20,20))
        draw.text((x+4,y+cell+20),'Generated draft - unverified',fill=(20,20,20))
    temp=folder/'apercu-photo.tmp.png';canvas.save(temp);temp.replace(folder/'apercu-photo.png')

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
    key_for=row_key
    seen=set(state['seen'])
    attempt=len(state['history'])+1
    stale=0
    for entry in reversed(state['history']):
        if entry.get('accepted'):break
        stale+=1
    new,replay=observation_batch(train,seen,limit,attempt)
    if not new and not replay:return 'WAITING_FOR_DATA'
    mode='NEW_REFERENCES' if new else 'REHEARSAL'
    lr=[5e-5,2e-5,1e-5,5e-6][(stale//2)%4]
    dashboard(observation='RUNNING',references_seen=len(seen),references_total=len(train),observation_pass=attempt,observation_mode=mode)
    print(f'OBSERVATION PHOTO : passe {attempt} | {mode} | nouvelles {len(new)} | rappel {len(replay)} | lr={lr}',flush=True)
    val_lookup={key_for(r):r for r in val}
    if not all(k in val_lookup for k in state['validation_ids']):raise ValueError('Fixed observation validation changed')
    chosen_val=[val_lookup[k] for k in state['validation_ids']]
    train_loader=DataLoader(RealPhotos(root,new+replay),batch_size=batch,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(92000+attempt))
    val_loader=DataLoader(RealPhotos(root,chosen_val),batch_size=batch,shuffle=False,num_workers=0)
    model.to(device);before=measure(model,val_loader,device);model.train()
    original={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    torch.manual_seed(72000+attempt)
    if device=='cuda':torch.cuda.manual_seed_all(72000+attempt)
    for step,data in enumerate(train_loader,1):
        opt.zero_grad(set_to_none=True);loss=photo_loss(model,*[x.to(device) for x in data])
        if not torch.isfinite(loss):raise ValueError('Nonfinite reference training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step==len(train_loader) or step%max(1,len(train_loader)//10)==0:dashboard(batch=step,batches=len(train_loader))
    after=measure(model,val_loader,device);accepted=after<before-1e-5
    state['state_dict']={k:v.detach().cpu().clone() for k,v in model.state_dict().items()} if accepted else original
    state['seen']=sorted(seen|{key_for(r) for r in new})
    state['history'].append({'new_photos':len(new),'replay':len(replay),'before_loss':before,'candidate_loss':after,'accepted':accepted,'pass':attempt,'mode':mode,'lr':lr})
    atomic_torch(path,state)
    dashboard(references_seen=len(state['seen']),references_total=len(train),observation_before=before,observation_after=after,observation_best=after if accepted else before)
    print(f"OBSERVATION PHOTO : {len(state['seen'])}/{len(train)} images examinees | perte {before:.6f} -> {after:.6f} | "+('ACCEPTE' if accepted else 'REJETE'),flush=True)
    print('Poids observation isoles : pas de promotion vers IA multivue ni 3D.',flush=True)
    if accepted or not (folder/'apercu-photo.png').is_file():
        try:
            if not accepted:model.load_state_dict(original,strict=True)
            preview(model,train,folder,device)
            print('Apercu genere localement : local/reference-observation/apercu-photo.png',flush=True)
        except Exception as exc:
            print('Apercu non disponible : '+type(exc).__name__,flush=True)
            if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
    return 'MORE_PHOTOS' if len(state['seen'])<len(train) else 'REHEARSAL'
