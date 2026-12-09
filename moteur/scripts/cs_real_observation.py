"""Incremental, isolated real-photo observation. No fabricated camera poses or geometry."""
import hashlib,json,random,traceback,copy
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw
import torch
from torch.utils.data import Dataset,DataLoader
from cs_models import VERSION,IMAGE_SIZE,text_tokens
from cs_photo_flow import FLOW_VERSION,SIZE,CSPhotoFlow,flow_loss,generate,visual_distance,target_rgb
from cs_reference_download import CONFIG,ROOT,verified_catalog_rows
from train_colorshift import atomic_torch
from cs_training_dashboard import update as dashboard
from cs_web_photos import approved_rows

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
def measure_generated(model,loader,device):
    model.eval();generated=[];references=[];offset=0
    for images,tokens,_ in loader:
        # Fixed independent noise, held-out vehicle groups, no reference pixels fed into generation.
        for n in range(len(images)):
            generated.append(generate(model,tokens[n:n+1].to(device),seed=74123+offset,steps=16).cpu())
            offset+=1
        references.append(((target_rgb(images)+1)/2).cpu())
    if not generated:raise ValueError('Empty reference validation')
    return visual_distance(torch.cat(generated),torch.cat(references))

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
        out=generate(model,text_tokens(r['name'])[None].to(device),seed=8011+i,steps=24)[0]
        rgb=(out[:3].permute(1,2,0).clamp(0,1).cpu().numpy()*255).round().astype(np.uint8)
        x=(i%2)*cell;y=(i//2)*(cell+42)
        canvas.paste(Image.fromarray(rgb,'RGB').resize((cell,cell),Image.Resampling.BICUBIC),(x,y))
        draw.text((x+4,y+cell+4),str(r['name'])[:32],fill=(20,20,20))
        draw.text((x+4,y+cell+20),'V2 64px draft - unverified',fill=(20,20,20))
    temp=folder/'apercu-photo-v2.tmp.png';canvas.save(temp);temp.replace(folder/'apercu-photo-v2.png')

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
    rows+=approved_rows(root,rows)
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    if not train or not val:
        print('References : corpus train/validation insuffisant.',flush=True);return 'WAITING_FOR_DATA'
    folder=ROOT/'local'/'reference-observation';folder.mkdir(parents=True,exist_ok=True)
    # Separate architecture and checkpoint. Never overwrite the original denoising model.
    path=folder/'observation-v2.pt'
    key=hashlib.sha256(str(root).encode()).hexdigest()
    torch.manual_seed(43019)
    model=CSPhotoFlow()
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state.get('architecture')!=FLOW_VERSION or state.get('library_key')!=key or state.get('kind')!='COLORSHIFT_PHOTO_FLOW':raise ValueError('Different observation library or architecture')
        valid={row_key(r) for r in rows}
        if not set(state['seen'])<=valid:raise ValueError('Previously observed photos changed or excluded; isolated checkpoint requires reset')
        model.load_state_dict(state['working_weights'],strict=True)
    else:
        state={'architecture':FLOW_VERSION,'kind':'COLORSHIFT_PHOTO_FLOW','library_key':key,'seen':[],'history':[],'validation_ids':[row_key(r) for r in sorted(val,key=row_key)[:16]],'qualified':False}
        print('PHOTO V2 : nouveau reseau global 64px initialise de zero, anciens poids conserves.',flush=True)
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
    # Allow a continuous optimization trajectory even if an individual proposal fails validation.
    # Only the independently scored best weights are used for previews.
    lr=[3e-4,2e-4,1e-4,5e-5][(stale//4)%4]
    dashboard(observation='RUNNING',references_seen=len(seen),references_total=len(train),observation_pass=attempt,observation_mode=mode,photo_architecture='FLOW_64',observation_before=None,observation_after=None,observation_best=None)
    print(f'PHOTO V2 : passe {attempt} | {mode} | nouvelles {len(new)} | rappel {len(replay)} | lr={lr}',flush=True)
    val_lookup={key_for(r):r for r in val}
    if not all(k in val_lookup for k in state['validation_ids']):raise ValueError('Fixed observation validation changed')
    chosen_val=[val_lookup[k] for k in state['validation_ids']]
    train_loader=DataLoader(RealPhotos(root,new+replay),batch_size=batch,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(92000+attempt))
    val_loader=DataLoader(RealPhotos(root,chosen_val),batch_size=batch,shuffle=False,num_workers=0)
    model.to(device)
    def weights():return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if 'best_weights' not in state:
        state['best_distance']=measure_generated(model,val_loader,device)
        state['best_weights']=weights()
    before=state['best_distance']
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    torch.manual_seed(72000+attempt)
    if device=='cuda':torch.cuda.manual_seed_all(72000+attempt)
    total=0.;steps=0;epochs=4
    for e in range(epochs):
        for step,(images,tokens,_) in enumerate(train_loader,1):
            opt.zero_grad(set_to_none=True)
            loss=flow_loss(model,images.to(device),tokens.to(device))
            if not torch.isfinite(loss):raise ValueError('Nonfinite flow training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            total+=float(loss.detach());steps+=1
            if step==len(train_loader) or step%max(1,len(train_loader)//10)==0:dashboard(epoch=e+1,epochs=epochs,batch=step,batches=len(train_loader))
    after=measure_generated(model,val_loader,device)
    accepted=after<before-1e-5
    state['working_weights']=weights()
    if accepted:
        state['best_weights']=weights();state['best_distance']=after
    elif (stale+1)%12==0:
        # Periodically explore again from the best independently evaluated point.
        state['working_weights']=state['best_weights']
    state['seen']=sorted(seen|{key_for(r) for r in new})
    state['history'].append({'new_photos':len(new),'replay':len(replay),'before_distance':before,'candidate_distance':after,'accepted':accepted,'pass':attempt,'mode':mode,'lr':lr,'flow_loss':total/steps})
    atomic_torch(path,state)
    dashboard(references_seen=len(state['seen']),references_total=len(train),visual_before=before,visual_candidate=after,visual_best=state['best_distance'],flow_loss=total/steps,observation_decision='ACCEPTED' if accepted else 'REJECTED')
    print(f"PHOTO V2 : {len(state['seen'])}/{len(train)} images | distance visuelle {before:.6f} -> {after:.6f} | "+('ACCEPTE' if accepted else 'REJETE'),flush=True)
    print('Distance visuelle approximative, pas une reconnaissance automobile ni une note commerciale.',flush=True)
    if accepted or not (folder/'apercu-photo-v2.png').is_file():
        try:
            model.load_state_dict(state['best_weights'],strict=True)
            preview(model,train,folder,device)
            print('Apercu genere localement : local/reference-observation/apercu-photo-v2.png',flush=True)
        except Exception as exc:
            print('Apercu non disponible : '+type(exc).__name__,flush=True)
            if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
    return 'MORE_PHOTOS' if len(state['seen'])<len(train) else 'REHEARSAL'
