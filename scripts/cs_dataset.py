"""Local dataset contract: independently reviewed, disjoint vehicle-group splits."""
import json,re,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from cs_models import IMAGE_SIZE,GRID_SIZE,VIEWS,RECON_VIEWS,text_tokens,camera_features

def safe_path(root,relative):
    if not isinstance(relative,str) or not relative.strip():raise ValueError('Missing dataset path')
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():raise ValueError('Dataset file missing or outside dataset')
    return path

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_manifest(path):
    root=path.parent.resolve();data=json.loads(path.read_text(encoding='utf-8-sig'))
    if data.get('schema')!=1:raise ValueError('Unsupported dataset schema')
    rows=data.get('samples')
    if not isinstance(rows,list) or not rows:raise ValueError('TRAINING_DATA_REQUIRED')
    groups={};identities={};ids=set();external_hashes=set()
    for row in rows:
        for k in ('id','name','group','split','license_proof','occupancy'):
            if not isinstance(row.get(k),str) or not row[k].strip():raise ValueError('Missing dataset field '+k)
        if row['id'] in ids:raise ValueError('Duplicate sample')
        ids.add(row['id'])
        if row['split'] not in ('train','validation','test'):raise ValueError('Invalid split')
        group=row['group'].strip().casefold();identity=row['name'].strip().casefold()
        for mapping,key in [(groups,group),(identities,identity)]:
            if key in mapping and mapping[key]!=row['split']:raise ValueError('Vehicle/group leakage across splits')
            mapping[key]=row['split']
        if row.get('training_rights_reviewed') is not True:raise ValueError('Training rights not confirmed')
        proof=safe_path(root,row['license_proof'])
        if not proof.stat().st_size or digest(proof)!=row.get('license_sha256'):raise ValueError('Invalid training evidence')
        images=row.get('images')
        if not isinstance(images,list) or len(images)!=24 or len(set(images))!=24:raise ValueError('24 distinct ordered views required')
        if row.get('views')!=[list(v) for v in VIEWS]:raise ValueError('Camera layout mismatch')
        for f in images:safe_path(root,f)
        safe_path(root,row['occupancy'])
        captures=row.get('reference_images',[])
        if not isinstance(captures,list) or len(captures)>20 or len(set(captures))!=len(captures):raise ValueError('Invalid reference captures')
        for f in captures:safe_path(root,f)
        external=row.get('external_references',[])
        if not isinstance(external,list) or len(external)>4:raise ValueError('Invalid external reference list')
        if external and (row['split']!='train' or row.get('identity_verified') is False):raise ValueError('External references require a named train sample')
        for item in external:
            from cs_reference_download import license_id,trusted_url
            if item.get('paired_identity_confirmed') is not True or item.get('camera')!='UNKNOWN' or not item.get('author') or not trusted_url(item.get('source_page',''),'commons.wikimedia.org'):raise ValueError('Unconfirmed external reference')
            lic=license_id(item.get('license_url',''))
            if not lic or lic.startswith('CC-BY-SA-') or lic!=item.get('license'):raise ValueError('Invalid external reference licence')
            h=digest(safe_path(root,item['path']))
            if h!=item.get('sha256') or h in external_hashes:raise ValueError('Invalid or duplicate external reference hash')
            external_hashes.add(h)
    if not all(s in groups.values() for s in ('train','validation','test')):raise ValueError('Independent train/validation/test groups required')
    return data

def image_tensor(path):
    with Image.open(path) as im:
        if im.mode!='RGBA':raise ValueError('Reference images must be RGBA')
        if im.width!=im.height:raise ValueError('Square image required')
        a=np.array(im.resize((IMAGE_SIZE,IMAGE_SIZE),Image.Resampling.LANCZOS),dtype=np.float32)/255
    a[:,:,:3]*=a[:,:,3:4]
    return torch.from_numpy(a.transpose(2,0,1).copy())*2-1

class VehicleDataset(Dataset):
    def __init__(self,manifest,rows,split,stage):
        self.root=manifest.parent.resolve();self.rows=[r for r in rows if r['split']==split];self.stage=stage
    def __len__(self):return len(self.rows)*(24 if self.stage=='photo' else 1)
    def __getitem__(self,i):
        if self.stage=='photo':
            row=self.rows[i//24];view=i%24
            return image_tensor(safe_path(self.root,row['images'][view])),text_tokens(row['name']),camera_features(*VIEWS[view])
        row=self.rows[i]
        images=torch.stack([image_tensor(safe_path(self.root,row['images'][j])) for j in RECON_VIEWS])
        vox=np.load(safe_path(self.root,row['occupancy']),allow_pickle=False)
        if vox.shape!=(GRID_SIZE,)*3 or not np.isin(vox,[0,1]).all() or not 0<vox.sum()<vox.size:raise ValueError('Invalid binary occupancy')
        return images,torch.from_numpy(vox.astype(np.float32))
