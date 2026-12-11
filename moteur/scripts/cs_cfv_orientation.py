"""CFV-supervised ColorShift orientation pilot; no third-party checkpoint pickle.
CFV: Catruna et al., Electronics 2023, 12(24), 4947, doi:10.3390/electronics12244947.
Dataset Apache-2.0. CFV right=90, ColorShift left=90.
"""
import math
from pathlib import Path
DATASET='fort-cyber/CFV-Dataset'
DATA_REV='e17aaeb4860b33757c582a57e5a05e70ec40b10e'
BACKBONE='facebook/dinov2-small'
BACKBONE_REV='ed25f3a31f01632728cabb09d1542f84ab7b0056'
PROTOCOL='cfv-dino-spatial-v1'
ANGLES=(0,16,14,17,3,18,15,19)
MIRROR=(0,7,6,5,4,3,2,1)

def cfv_class(degrees):
    a=float(degrees)
    if not math.isfinite(a) or not 0<=a<=360:raise ValueError('Invalid CFV angle')
    return int(((-a)%360+22.5)//45)%8

def propose(original,cut,flipped,quality,qualified):
    """Eight horizontal classes only. Scores are probabilities, not calibrated confidence."""
    if any(len(s)!=8 or not all(math.isfinite(float(x)) and 0<=x<=1 for x in s) or abs(sum(s)-1)>.01 for s in (original,cut,flipped)):
        raise ValueError('Invalid orientation probabilities')
    reflected=[flipped[MIRROR[i]] for i in range(8)]
    combined=[(original[i]+cut[i]+reflected[i])/3 for i in range(8)]
    ranks=sorted(range(8),key=lambda i:combined[i],reverse=True)
    a,b=ranks[:2]
    agreement=all(max(range(8),key=lambda i:s[i])==a for s in (original,cut,reflected))
    margin=combined[a]-combined[b]
    decision,reason=quality
    angle=ANGLES[a] if qualified and agreement and combined[a]>=.65 and margin>=.20 and decision!='rejected' else None
    return dict(decision=decision,reason=reason,angle=angle,candidate_angle=ANGLES[a] if decision!='rejected' else None,
                mirror_agrees=max(range(8),key=lambda i:cut[i])==max(range(8),key=lambda i:reflected[i]),
                angle_margin=round(margin,3),orientation_score=round(combined[a],3),quality_margin=None)

def quality_check(row,rgba):
    """Independent basic quality screening; not a trained occlusion detector."""
    import numpy as np
    title=str(row.get('title','')).casefold()
    import re
    if re.search(r'\b(snow-covered|covered in snow|sous la neige|enneig[eé]|snow covered)\b',title):
        return 'rejected','snow_obstruction'
    q=row.get('weak_mask_quality',{})
    if q.get('target_resolution',0)<512 or q.get('native_crop_long_edge',0)<448:
        return 'pending','low_resolution'
    if q.get('component_fraction',0)<.95:
        return 'pending','uncertain_mask'
    a=np.asarray(rgba.resize((256,256)),dtype=np.float32)/255
    m=a[:,:,3]>.95
    if not m.any():return 'pending','uncertain_mask'
    rgb=a[:,:,:3].mean(-1)
    dx=np.diff(rgb,axis=1)[m[:,1:]&m[:,:-1]]
    dy=np.diff(rgb,axis=0)[m[1:,:]&m[:-1,:]]
    if not len(dx) or not len(dy) or float(np.mean(abs(dx))+np.mean(abs(dy)))<.025:
        return 'pending','blurry_or_obscured'
    # Passing basic checks is not proof of absence of snow/occlusion.
    return 'pending','basic_quality_pass'

def preprocess(image):
    from PIL import Image,ImageOps
    import numpy as np
    import torch
    image=ImageOps.contain(image.convert('RGB'),(224,224),Image.Resampling.BICUBIC)
    canvas=Image.new('RGB',(224,224),(127,127,127))
    canvas.paste(image,((224-image.width)//2,(224-image.height)//2))
    t=torch.from_numpy(np.array(canvas).copy()).permute(2,0,1).float()/255
    return (t-t.new_tensor([.485,.456,.406])[:,None,None])/t.new_tensor([.229,.224,.225])[:,None,None]

def features(backbone,images):
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        x=backbone(pixel_values=torch.stack([preprocess(im) for im in images])).last_hidden_state
        spatial=x[:,1:].transpose(1,2).reshape(len(images),384,16,16)
        pooled=F.adaptive_avg_pool2d(spatial,(2,4)).flatten(1)
        return torch.cat((x[:,0],pooled),1).float()

def head():
    from torch import nn
    return nn.Sequential(nn.LayerNorm(3456),nn.Linear(3456,256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,8))

def atomic(path,data):
    import torch
    tmp=path.with_suffix('.tmp')
    torch.save(data,tmp);tmp.replace(path)

def prepare_features(data,split,backbone,root,stop,publish):
    import torch
    from PIL import ImageOps
    # Fixed subsample: one annotated frame every five degrees, plus mirror.
    # Cache completed chunks atomically, so stopping does not discard work.
    ids=list(data['identity']);angles=list(data['angle'])
    chosen=[i for i,a in enumerate(angles) if int(a)%5==0 and int(a)<360]
    if not chosen:raise ValueError('Empty CFV split')
    packs=[]
    for start in range(0,len(chosen),32):
        if stop.is_set():return None
        path=root/f'{split}-{start:05d}.pt'
        part=chosen[start:start+32]
        if path.is_file():
            c=torch.load(path,map_location='cpu',weights_only=True)
            if c.get('protocol')!=PROTOCOL or c.get('indices')!=part:raise ValueError('Incompatible CFV feature cache')
        else:
            xs=[];ys=[];groups=[]
            for i in part:
                row=data[i];im=row['image'].convert('RGB');label=cfv_class(row['angle'])
                xs.extend((im,ImageOps.mirror(im)));ys.extend((label,MIRROR[label]));groups.extend((int(ids[i]),)*2)
            x=torch.cat([features(backbone,xs[i:i+8]) for i in range(0,len(xs),8)])
            c=dict(protocol=PROTOCOL,indices=part,x=x,y=torch.tensor(ys),groups=torch.tensor(groups))
            atomic(path,c)
        packs.append(c)
        publish('CFV_FEATURES',current_file=split,files_done=min(start+32,len(chosen)),files_total=len(chosen))
    return tuple(torch.cat([p[k] for p in packs]) for k in ('x','y','groups'))

def fit(train,test,stop,publish):
    import torch
    import torch.nn.functional as F
    x,y,g=train;tx,ty,tg=test
    if set(g.tolist())&set(tg.tolist()):raise ValueError('CFV train/test identity overlap')
    if len(set(g.tolist()))<8 or len(set(tg.tolist()))<2 or len(set(y.tolist()))!=8 or len(set(ty.tolist()))!=8:raise ValueError('Insufficient CFV coverage')
    torch.manual_seed(771);model=head();opt=torch.optim.AdamW(model.parameters(),lr=.0005)
    for epoch in range(20):
        if stop.is_set():return None
        model.train()
        for idx in torch.randperm(len(x)).split(128):
            if stop.is_set():return None
            opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x[idx]),y[idx]);loss.backward();opt.step()
        publish('CFV_TRAINING',files_done=epoch+1,files_total=20,current_file='classificateur')
    model.eval()
    with torch.no_grad():
        pred=model(tx).argmax(1)
        acc=float((pred==ty).float().mean())
        recalls=[float((pred[ty==i]==i).float().mean()) for i in range(8)]
    return dict(protocol=PROTOCOL,weights=model.state_dict(),accuracy=acc,min_recall=min(recalls),test_count=len(ty),train_count=len(y),qualified=acc>=.80 and min(recalls)>=.60)

def load_backbone(publish,stop):
    """Resolve the pinned files locally before any network access."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoModel
    files={}
    for name in ('config.json','model.safetensors'):
        if stop.is_set():return None
        publish('LOADING',current_file='Cache DINOv2 : '+name)
        try:
            files[name]=Path(hf_hub_download(BACKBONE,filename=name,revision=BACKBONE_REV,local_files_only=True))
        except LocalEntryNotFoundError:
            publish('DOWNLOAD_BACKBONE',current_file='DINOv2 : '+name)
            files[name]=Path(hf_hub_download(BACKBONE,filename=name,revision=BACKBONE_REV,etag_timeout=10))
    if stop.is_set():return None
    if files['config.json'].parent!=files['model.safetensors'].parent:
        raise ValueError('Snapshot DINOv2 incoherent')
    publish('LOADING',current_file='DINOv2 : poids locaux vers CPU')
    # A local directory + local_files_only prevent Hub requests even if the
    # internet is disconnected. Never replace the pinned architecture.
    return AutoModel.from_pretrained(str(files['config.json'].parent),local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()

def load_or_train(root,stop,publish):
    import torch
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    backbone=load_backbone(publish,stop)
    if backbone is None or stop.is_set():return None
    path=root/'orientation.pt'
    publish('LOADING',current_file='CFV : classificateur local')
    if path.is_file():
        c=torch.load(path,map_location='cpu',weights_only=True)
        if c.get('protocol')!=PROTOCOL:raise ValueError('Incompatible CFV checkpoint')
    else:
        from datasets import load_dataset
        publish('DOWNLOADING',current_file='CFV dataset (1.66 GB)',files_done=0,files_total=0)
        data=load_dataset(DATASET,revision=DATA_REV)
        train=prepare_features(data['train'],'train',backbone,root,stop,publish)
        if train is None:return None
        test=prepare_features(data['test'],'test',backbone,root,stop,publish)
        if test is None:return None
        c=fit(train,test,stop,publish)
        if c is None:return None
        atomic(path,c)
    publish('LOADING',current_file='CFV : initialisation du classificateur')
    model=head();model.load_state_dict(c['weights']);model.eval()
    info={k:c[k] for k in ('accuracy','min_recall','test_count','train_count','qualified')}
    def predict(images):
        with torch.no_grad():return model(features(backbone,images)).softmax(-1).tolist()
    publish('LOADING',current_file='CFV : verification inference CPU')
    from PIL import Image
    check=predict([Image.new('RGB',(224,224),(127,127,127))])
    if len(check)!=1 or len(check[0])!=8 or not all(math.isfinite(x) for x in check[0]):raise ValueError('CFV inference invalide')
    return predict,info
