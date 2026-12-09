"""Permanent conservative cleanup of the user's local 3DRealCar 0-200 batch."""
import argparse,hashlib,json,math,os,re,stat,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from cs_3drealcar_inventory import OUT,save

SCAN=re.compile(r'^20\d{2}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}$')
FRAME=re.compile(r'^frame_(\d+)\.(jpg|jpeg|png)$',re.I)
MESHES={'export_refined.obj','textured_output.obj','texture_output.obj','export.obj'}
MIN_KEEP=48
WINDOW=18

def ordinary(p):
    try:
        s=p.lstat()
        return not p.is_symlink() and not (getattr(s,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',1024))
    except OSError:return False

def fingerprint(p):
    s=p.stat()
    return [s.st_size,s.st_mtime_ns]

def photo(p):
    try:
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            w,h=im.size
            if min(w,h)<32:return None
            im.thumbnail((320,320),Image.Resampling.LANCZOS)
            gray=np.asarray(im.convert('L'),dtype=np.float32)
            lap=gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]-4*gray[1:-1,1:-1]
            sharp=float(np.var(lap))
            contrast=float(np.percentile(gray,95)-np.percentile(gray,5))
            exposure=float(((gray<12)|(gray>247)).mean())
            # Moderate sharpness preference, penalize clipping and low contrast.
            score=math.log1p(sharp)+.008*contrast-2*exposure
            thumb=np.asarray(im.resize((64,64),Image.Resampling.LANCZOS),dtype=np.int16)
            tiny=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
            bits=(tiny[:,1:]>tiny[:,:-1]).flatten()
            dh=sum(int(v)<<i for i,v in enumerate(bits))
            return dict(size=(w,h),score=score,thumb=thumb,dh=dh)
    except (OSError,ValueError,Image.DecompressionBombError):return None

def similar(a,b):
    if a['size']!=b['size'] or (a['dh']^b['dh']).bit_count()>4:return False
    diff=np.abs(a['thumb']-b['thumb'])
    return float(diff.mean())<=3.5 and float(np.percentile(diff,95))<=12

def scan_folders(root):
    # Only immediate timestamp directories with a known mesh, no traversal of reparse points.
    for p in sorted(root.iterdir()):
        if not SCAN.fullmatch(p.name) or not ordinary(p) or not p.is_dir():continue
        if not any((p/n).is_file() and ordinary(p/n) and (p/n).stat().st_size>0 for n in MESHES):continue
        yield p

def plan_scan(folder):
    frames=[]
    for p in folder.iterdir():
        m=FRAME.fullmatch(p.name)
        if m and ordinary(p) and p.is_file():frames.append((int(m[1]),p))
    frames.sort(key=lambda t:(t[0],t[1].name))
    # Preserve the first/last frame and a periodic temporal anchor, plus unrecognized images.
    # A time anchor is not an angle: no claim of calibrated angular coverage.
    protected={i for i in range(0,len(frames),max(1,len(frames)//MIN_KEEP))}
    if frames:protected.add(len(frames)-1)
    if len(frames)<=MIN_KEEP:return len(frames),[]
    kept=[];remove=[]
    stems={}
    for _,p in frames:stems[p.stem.casefold()]=stems.get(p.stem.casefold(),0)+1
    # Compare only nearby original frame numbers, never arbitrary similar cars or distant poses.
    # Delete only when directly represented by a retained image; no transitive duplicate chains.
    for i,(number,p) in enumerate(frames):
        sig=fingerprint(p);f=photo(p)
        if f is None:continue
        current=dict(number=number,path=p,index=i,features=f,sig=sig,protected=i in protected)
        kept=[k for k in kept if number-k['number']<=WINDOW]
        duplicate=next((k for k in reversed(kept) if similar(f,k['features']) and k['features']['score']>=f['score']),None)
        if not current['protected'] and duplicate is not None and stems[p.stem.casefold()]==1:
            remove.append((current,duplicate))
        else:
            kept.append(current)
    # Strictly preserve at least MIN_KEEP, even if a future policy changes anchors.
    remove=remove[:max(0,len(frames)-MIN_KEEP)]
    result=[]
    for item,anchor in remove:
        p=item['path'];camera=p.with_suffix('.json')
        # JSON may be paired metadata; only exact stem, never global calibration, depth or masks.
        side=None
        if camera.is_file() and ordinary(camera):
            side={'name':camera.name,'sig':fingerprint(camera)}
        result.append({'name':p.name,'sig':item['sig'],'keep':anchor['path'].name,'keep_sig':anchor['sig'],'camera':side,'reason':'near_identical_adjacent_frame'})
    return len(frames),result

def plan(root):
    if not ordinary(root) or not root.is_dir() or root.name!='0-200':raise ValueError('Le dossier exact 0-200 est requis, sans lien ni jonction.')
    entries=[];total=0;removed=0;estimated=0
    folders=list(scan_folders(root))
    for i,folder in enumerate(folders,1):
        n,rows=plan_scan(folder);total+=n;removed+=len(rows)
        estimated+=sum(r['sig'][0]+(r['camera']['sig'][0] if r['camera'] else 0) for r in rows)
        entries.append({'scan':folder.name,'images':n,'remove':rows})
        print(f'{i}/{len(folders)} | {folder.name} | {n} photos | {len(rows)} doublons a supprimer',flush=True)
    return dict(schema=1,root=str(root.resolve()),scans=entries,photos=total,planned=removed,estimated_bytes=estimated)

def apply(root,data):
    if str(root.resolve())!=data['root'] or not ordinary(root) or root.name!='0-200':raise ValueError('Dossier modifie')
    summary=dict(photos_deleted=0,cameras_deleted=0,bytes_deleted=0,skipped=0,errors=0)
    # Persist a per-file deletion journal, not a backup.
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'suppression-journal.jsonl').open('a',encoding='utf-8') as journal:
        for entry in data['scans']:
            folder=root/entry['scan']
            if not SCAN.fullmatch(entry['scan']) or not ordinary(folder) or not folder.is_dir() or folder.resolve().parent!=root.resolve():
                summary['skipped']+=len(entry['remove']);continue
            for row in entry['remove']:
                p=folder/row['name'];anchor=folder/row['keep']
                if not FRAME.fullmatch(p.name) or p.name!=row['name'] or not FRAME.fullmatch(anchor.name) or anchor.name!=row['keep'] or p==anchor:
                    summary['skipped']+=1;continue
                try:
                    if not ordinary(p) or not ordinary(anchor) or fingerprint(p)!=row['sig'] or fingerprint(anchor)!=row['keep_sig']:
                        summary['skipped']+=1;continue
                    # Re-evaluate the retained representative before irreversible removal.
                    a,b=photo(p),photo(anchor)
                    if a is None or b is None or not similar(a,b) or b['score']<a['score']:
                        summary['skipped']+=1;continue
                    side=row['camera'];camera=p.with_suffix('.json')
                    # Do not delete the photo if its associated metadata changed during analysis.
                    if side and (camera.name!=side['name'] or not ordinary(camera) or fingerprint(camera)!=side['sig']):
                        summary['skipped']+=1;continue
                    if not side and camera.exists():
                        summary['skipped']+=1;continue
                    p.unlink()
                    summary['photos_deleted']+=1;summary['bytes_deleted']+=row['sig'][0]
                    journal.write(json.dumps({'scan':entry['scan'],'file':p.name,'action':'deleted','kept':anchor.name})+'\n');journal.flush()
                    if side:
                        camera.unlink()
                        summary['cameras_deleted']+=1;summary['bytes_deleted']+=side['sig'][0]
                        journal.write(json.dumps({'scan':entry['scan'],'file':camera.name,'action':'deleted'})+'\n');journal.flush()
                except OSError:
                    summary['errors']+=1
            print(f"{entry['scan']} | total supprime : {summary['photos_deleted']} photos",flush=True)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--delete',action='store_true');a=p.parse_args()
    root=Path.home()/'Downloads'/'0-200'
    if (OUT.parent/'worker.json').exists():
        print('Arreter ColorShift avant le nettoyage.');return 2
    print('Dossier cible : '+str(root),flush=True)
    data=plan(root);save(OUT/'nettoyage-plan.json',data)
    print(f"Photos detectees : {data['photos']} | suppression proposee : {data['planned']} | espace estime : {data['estimated_bytes']/1024**3:.2f} Gio",flush=True)
    if not a.delete or not data['planned']:return 0
    if input('Suppression DEFINITIVE dans 0-200, sans corbeille. Taper SUPPRIMER : ').strip().upper()!='SUPPRIMER':
        print('Aucune suppression.');return 2
    result=apply(root,data);save(OUT/'nettoyage-bilan.json',result)
    print(json.dumps(result,indent=2),flush=True)
    print('Photos uniques et maillages conserves. Pas de garantie de couverture angulaire sans calibration.',flush=True)
    return 0 if not result['errors'] else 1

if __name__=='__main__':raise SystemExit(main())
