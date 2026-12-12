"""Read local reference cutouts and build genuinely excluded target exercises."""
import random,math,json
from functools import lru_cache
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from cs_v4_models import pose_features
from cs_common_vehicles import is_common
from cs_reference_identity import coherent_references
from cs_angle_labels import angle,training_label,valid_index,VIEWS as LABEL_VIEWS
def rgba(path,size=None):
    with Image.open(path) as im:
        im=im.convert('RGBA')
        if size:im=im.resize((size,size),Image.Resampling.LANCZOS)
        a=np.array(im,dtype=np.float32)/255
    a[:,:,:3]*=a[:,:,3:4]
    return torch.from_numpy(a.transpose(2,0,1).copy())*2-1
def reference(t):
    a=(t[3:4]+1)/2
    return (t[:3]+1)+ (1-a)-1
def ref_file(path):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGBA')
        bg=Image.new('RGBA',im.size,(127,127,127,255));bg.alpha_composite(im)
        im=ImageOps.pad(bg.convert('RGB'),(256,256),method=Image.Resampling.LANCZOS,color=(127,127,127))
        return torch.from_numpy(np.array(im,dtype=np.float32).transpose(2,0,1).copy()/127.5-1)
@lru_cache(maxsize=8192)
def _detail_hint(path,sha):
    # A small, cached foreground contrast measurement. Not a calibrated
    # blur classifier: smooth paint is not grounds for rejecting a photo.
    try:
        with Image.open(path) as im:
            a=np.asarray(im.convert('RGBA').resize((192,192),Image.Resampling.LANCZOS),dtype=np.float32)/255
        rgb=a[:,:,:3].mean(-1);m=a[:,:,3]>.95
        dx=np.abs(np.diff(rgb,axis=1))[m[:,1:]&m[:,:-1]]
        dy=np.abs(np.diff(rgb,axis=0))[m[1:,:]&m[:-1,:]]
        if not len(dx) or not len(dy):return 1.
        return .8+.5*min(1.,float((dx.mean()+dy.mean())/.10))
    except (OSError,ValueError):return 1.

def quality_weight(row,review_root=None):
    q=row.get('weak_mask_quality',{})
    resolution=q.get('target_resolution',256)
    w=1.+.25*max(0,min(3,math.log2(max(256,resolution)/256)))
    w*=.75+.25*max(0,min(1,q.get('component_fraction',1.)))
    if row.get('target') and row.get('weak_mask_sha256'):
        w*=_detail_hint(str(row['target']),row['weak_mask_sha256'])
    if review_root is not None:
        try:
            # Identifier and digest must match; never use the experimental pilot.
            from cs_angle_labels import ID
            if ID.fullmatch(row['id']):
                d=json.loads((Path(review_root)/(row['id']+'.json')).read_text(encoding='utf-8'))
                if d.get('id')==row['id'] and d.get('sha256')==row.get('sha256') and d.get('decision')=='accepted':w*=1.5
        except (OSError,ValueError,TypeError,KeyError,AttributeError):pass
    return w

def quality_order(pool,rng,review_root=None):
    # Weighted sampling without replacement preserves coverage and diversity.
    return sorted(pool,key=lambda row:-math.log(max(1e-12,rng.random()))/quality_weight(row,review_root))

def preferred_order(items,group):
    # Keep diversity even when the corpus already contains many rare cars.
    ordinary=[x for x in items if is_common(group(x))]
    others=[x for x in items if not is_common(group(x))]
    out=[]
    while ordinary or others:
        source=ordinary if len(out)%5!=4 else others
        if not source:source=ordinary or others
        out.append(source.pop(0))
    return out

def exercises(rows,split,seed,limit=24,allow_self=False):
    known=lambda r:valid_index(training_label(r)) if split=='train' else angle(r) is not None
    by=defaultdict(list)
    for r in rows:
        if r['split']==split:by[r['group']].append(r)
    rng=random.Random(seed);groups=list(by);rng.shuffle(groups);out=[]
    if split=='train':
        # Rotate eligible multi-view groups across cycles instead of always
        # selecting the same highest-resolution groups. Keep quality weighting.
        groups.sort(key=lambda g:-math.log(max(1e-12,rng.random()))/
                    max(quality_weight(r) for r in by[g]))
    else:
        groups.sort(key=lambda g:max(r.get('weak_mask_quality',{}).get('target_resolution',256) for r in by[g]),reverse=True)
    ordered=preferred_order(groups,lambda g:g)
    ordered.sort(key=lambda g:any(known(r) for r in by[g]),reverse=True)
    for group in ordered:
        pool=by[group].copy();rng.shuffle(pool)
        pool.sort(key=lambda r:(angle(r) is not None,known(r),r.get('weak_mask_quality',{}).get('target_resolution',256)),reverse=True)
        used=0
        for target in pool:
            # A generation may contain distinct paint, body and conversion variants.
            refs=coherent_references(target,pool,5)
            if len(refs)>=2:out.append((refs,target,True));used+=1
            elif allow_self:out.append(([target],target,False));used+=1
            if len(out)>=limit:return out
            if used>=2:break
    return out
def real_tensors(exercise,device,weak_poses=False):
    refs,target,held=exercise
    # Neutralize the background for every exercise. Keep the native target resolution.
    inputs=torch.stack([reference(rgba(Path(r['target']),512)) for r in refs])[None].to(device)
    def ref_angle(r):
        i=training_label(r) if weak_poses else r.get('angle_index')
        return LABEL_VIEWS[i] if valid_index(i) else None
    poses=torch.stack([pose_features(ref_angle(r),True) for r in refs])[None].to(device)
    return inputs,poses,rgba(Path(target['target'])),held

def self_exercises(rows,split,seed,limit=8,rotate=False,review_root=None):
    known=lambda r:valid_index(training_label(r)) if split=='train' else angle(r) is not None
    pool=[r for r in rows if r['split']==split]
    rng=random.Random(seed);rng.shuffle(pool)
    if rotate:
        if split=='train' and review_root is not None:
            # Bound image inspection per cycle; every candidate remains eligible.
            pool=quality_order(pool[:max(limit*4,limit)],rng,review_root)
        # Sample across the entire corpus, not only the highest-resolution tier.
        # Reserve half the slots for native HR and half for a shuffled broad pool.
        hr=preferred_order([r for r in pool if r.get('weak_mask_quality',{}).get('target_resolution',256)>=512],lambda r:r['group'])
        chosen=hr[:limit//2]
        ids={r['sha256'] for r in chosen}
        broad=preferred_order([r for r in pool if r['sha256'] not in ids],lambda r:r['group'])
        chosen+=broad[:limit-len(chosen)]
        return [([r],r,False) for r in chosen]
    pool.sort(key=lambda r:(angle(r) is not None,known(r),r.get('weak_mask_quality',{}).get('target_resolution',256)),reverse=True)
    ordered=preferred_order(pool,lambda r:r['group'])
    ordered.sort(key=lambda r:(angle(r) is not None,known(r)),reverse=True)
    return [([r],r,False) for r in ordered[:limit]]
