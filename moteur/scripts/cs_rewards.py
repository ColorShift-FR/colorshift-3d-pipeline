"""Independent, fixed reference scoring; no pretrained evaluator or self-labelled targets."""
import torch
from cs_models import RECON_VIEWS,VIEWS,text_tokens,camera_features,sample_photo
from cs_dataset import VehicleDataset
from cs_training_dashboard import update as dashboard

def overlap(a,b):
    a,b=a.bool(),b.bool()
    union=(a|b).sum().item()
    return (a&b).sum().item()/union if union else 0.0

def photo_points(pred,target):
    # Both inputs premultiplied RGBA in [0,1]. Score only the union of foreground masks.
    a,b=pred[3]>=.5,target[3]>=.5
    union=a|b
    if not b.any() or not union.any():return 0.0
    error=(pred[:3,union]-target[:3,union]).abs().mean().item()
    return 100*(.75*overlap(a,b)+.25*overlap(a,b)*(1-error))

def shape_points(pred,target):
    a,b=pred>=.5,target>=.5
    if not b.any():return 0.0
    volume=overlap(a,b)
    projections=sum(overlap(a.any(dim=i),b.any(dim=i)) for i in range(3))/3
    return 100*(.8*volume+.2*projections)

def accept(old,new,stage,minimum=.05):
    # Never accept a worse overall score; tolerate at most .25 points on other controls.
    keys=('photo','mesh_reference','mesh_generated')
    own='photo' if stage=='photo' else 'mesh_generated'
    return new[own]-old[own]>=minimum and sum(new[k] for k in keys)>sum(old[k] for k in keys) and all(new[k]>=old[k]-.25 for k in keys if k!=own)

@torch.inference_mode()
def evaluate(photo,mesh,manifest,rows,device,split='validation',steps=24):
    dataset=VehicleDataset(manifest,rows,split,'mesh')
    if not len(dataset):raise ValueError('Empty evaluation split')
    photo.eval();mesh.eval()
    totals={'photo':0.,'mesh_reference':0.,'mesh_generated':0.};details=[]
    for i,row in enumerate(dataset.rows):
        refs,target=dataset[i]
        # Fixed per-view seeds and cameras; the generated images never come from the reference files.
        tokens=text_tokens(row['name'])[None].to(device)
        generated=torch.stack([sample_photo(photo,tokens,camera_features(*VIEWS[j])[None].to(device),seed=80000+i*24+j,steps=steps)[0].cpu() for j in RECON_VIEWS])
        p=sum(photo_points(a,(b+1)/2) for a,b in zip(generated,refs))/len(RECON_VIEWS)
        mr=mesh(refs[None].to(device)).sigmoid()[0].cpu()
        mg=mesh((generated[None]*2-1).to(device)).sigmoid()[0].cpu()
        result={'photo':p,'mesh_reference':shape_points(mr,target),'mesh_generated':shape_points(mg,target)}
        for k in totals:totals[k]+=result[k]
        details.append({'id':row['id'],**result})
        dashboard(batch=i+1,batches=len(dataset))
    return {k:v/len(dataset) for k,v in totals.items()},details
