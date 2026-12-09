"""Read-only inventory of a local 3DRealCar release, with no automatic training approval."""
import argparse,json,os,re,shutil,zipfile
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'local'/'3drealcar'
MESHES=('export_refined.obj','textured_output.obj','texture_output.obj','export.obj')
ARCHIVES=('.zip','.7z','.rar','.tar','.gz')
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_suffix('.tmp');t.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(path)
def frame_key(p):
    return [int(x) if x.isdigit() else x.casefold() for x in re.split(r'(\d+)',p.name)]
def json_keys(p):
    if not p.is_file():return []
    try:
        if p.stat().st_size>4*1024**2:return ['METADATA_TOO_LARGE']
        v=json.loads(p.read_text(encoding='utf-8-sig'))
        return sorted(v) if isinstance(v,dict) else ['NOT_OBJECT']
    except (OSError,ValueError):return ['INVALID_JSON']
def inventory(root):
    root=root.resolve()
    if not root.is_dir():raise ValueError('Dossier introuvable : '+str(root))
    result=[];archives=[];errors=[]
    for current,dirs,files in os.walk(root,followlinks=False,onerror=lambda e:errors.append(type(e).__name__)):
        folder=Path(current)
        dirs[:]=sorted(d for d in dirs if not (folder/d).is_symlink() and (folder/d).resolve().is_relative_to(root))
        actual={n.casefold():n for n in files}
        for name in files:
            p=folder/name
            if p.suffix.lower() in ARCHIVES and not p.is_symlink():archives.append(p.relative_to(root).as_posix())
        frames=sorted((folder/n for n in files if n.casefold().startswith('frame_') and Path(n).suffix.lower() in ('.jpg','.jpeg','.png') and not (folder/n).is_symlink()),key=frame_key)
        meshes=[folder/actual[n] for n in MESHES if n in actual and not (folder/actual[n]).is_symlink()]
        if not frames and not meshes:continue
        poses={Path(n).stem.casefold() for n in files if n.casefold().startswith('frame_') and Path(n).suffix.lower()=='.json' and not (folder/n).is_symlink()}
        paired=sum(p.stem.casefold() in poses for p in frames)
        sample=next((folder/actual.get(p.stem.casefold()+'.json','') for p in frames if p.stem.casefold() in poses),None)
        rel=lambda p:p.relative_to(root).as_posix()
        result.append({'scan_id':rel(folder),'images':len(frames),'paired_camera_files':paired,'mesh_files':[rel(p) for p in meshes if p.stat().st_size>0],
            'candidate_mesh':next((rel(p) for p in meshes if p.stat().st_size>0),None),
            'camera_keys':json_keys(sample) if sample else [],'info_keys':json_keys(folder/actual.get('info.json','info.json')),
            'identity_status':'UNVERIFIED','geometry_status':'REVIEW_REQUIRED','rights_status':'REVIEW_REQUIRED',
            'frames':[rel(p) for p in frames]})
    result.sort(key=lambda r:r['scan_id'])
    stats={'scans':len(result),'scans_with_mesh':sum(bool(r['mesh_files']) for r in result),'scans_with_photos':sum(bool(r['images']) for r in result),'scans_with_pairs':sum(r['paired_camera_files']>0 for r in result),'photos':sum(r['images'] for r in result),'paired_camera_files':sum(r['paired_camera_files'] for r in result),'archives':len(archives),'errors':len(errors)}
    return {'schema':1,'origin':'3DREALCAR_UNREVIEWED','root':str(root),'stats':stats,'archives':archives,'scans':result,'scan_errors':errors}
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path.home()/'Downloads'/'0-200');a=p.parse_args()
    root=a.root
    if not root.is_dir():
        raw=input('Dossier 3DRealCar decompresse : ').strip().strip('"')
        if not raw:return 2
        root=Path(raw)
    d=inventory(root)
    save(OUT/'inventory.json',d)
    lines=['3DRealCar - inventaire local (pas une qualification)']
    for k,v in d['stats'].items():lines.append(f'{k}: {v}')
    if d['stats']['archives']:lines.append('Archives detectees : les decompresser avant import si necessaire. Aucun fichier extrait automatiquement.')
    for r in d['scans'][:3]:lines.append(f"Exemple : {r['scan_id']} | photos={r['images']} | cameras={r['paired_camera_files']} | maillage={bool(r['candidate_mesh'])} | cles camera={r['camera_keys']} | cles info={r['info_keys']}")
    lines.append('Aucun fichier source modifie ; aucune image ou geometrie envoyee. Aucun apprentissage active.')
    report='\n'.join(lines)+'\n';(OUT/'bilan.txt').write_text(report,encoding='utf-8');print(report,flush=True)
    print('Rapport : '+str(OUT/'bilan.txt'),flush=True)
    return 0 if d['stats']['scans'] else 2
if __name__=='__main__':raise SystemExit(main())
