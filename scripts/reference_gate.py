"""Bind the accepted photo set to exact source and evidence; not an authenticity certificate."""
from pathlib import Path
import hashlib,json,math

def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def image_hashes(folder):
    folder=Path(folder)
    names=sorted(p.name for p in folder.glob('*.png'))
    if len(names)!=24: raise ValueError('Expected exactly 24 images')
    return {name:digest(folder/name) for name in names}
def check_rows(rows,names):
    if len(rows)!=len(names) or {r['image'] for r in rows}!=set(names): raise ValueError('Missing or duplicated measurements')
    for r in rows:
        for k,t in [('iou',.98),('edge_ssim',.90),('inliers',.85),('dino',.92),('matches',12)]:
            if not isinstance(r.get(k),(float,int)) or not math.isfinite(r[k]) or r[k]<t: raise ValueError('Unqualified metric '+k)
        if not isinstance(r.get('lpips'),(float,int)) or not math.isfinite(r['lpips']) or r['lpips']<0 or r.get('pass') is not True: raise ValueError('Unqualified LPIPS or pass flag')
def seal(folder,source,license_path,rows):
    folder=Path(folder); images=image_hashes(folder); check_rows(rows,images)
    data={'schema':1,'source_sha256':digest(source),'license_sha256':digest(license_path),'cameras_sha256':digest(folder/'cameras.json'),'images':images,'metrics':rows}
    (folder/'qualification.json').write_text(json.dumps(data,indent=2,allow_nan=False))
def verify_reference(folder,source,license_path):
    folder=Path(folder); data=json.loads((folder/'qualification.json').read_text())
    if data['schema']!=1 or data['source_sha256']!=digest(source) or data['license_sha256']!=digest(license_path): raise ValueError('Reference belongs to a different source or license')
    if data['cameras_sha256']!=digest(folder/'cameras.json') or data['images']!=image_hashes(folder): raise ValueError('Modified reference image or camera manifest')
    check_rows(data['metrics'],data['images'])
    return data
