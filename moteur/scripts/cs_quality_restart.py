"""One-time, resumable V14 Photo reset. Never delete the dataset or teacher cache."""
from pathlib import Path
import json,time

FILES=('working.pt','photo.pt','mesh9-working.pt','mesh9.pt','report.json')
PREVIEWS=('index.html','photo-2k.png','brouillon.glb')
MARKER='v14-fresh-start.json'

def restart_once(weights,preview):
    weights=Path(weights);preview=Path(preview)
    weights.mkdir(parents=True,exist_ok=True)
    marker=weights/MARKER
    if marker.is_file():
        with marker.open(encoding='utf-8') as f:info=json.load(f)
        if info.get('schema')!=1:raise ValueError('Invalid V14 restart marker')
        return False
    archive=weights/'pre-v14'
    archive.mkdir(exist_ok=True)
    for folder,names,dest in ((weights,FILES,archive),(preview,PREVIEWS,archive/'preview')):
        for name in names:
            src=folder/name;dst=dest/name
            if not src.is_file():continue
            if dst.exists():raise RuntimeError('V14 restart archive conflict: '+name)
            dest.mkdir(parents=True,exist_ok=True)
            src.replace(dst)
    temp=marker.with_suffix('.tmp')
    temp.write_text(json.dumps({'schema':1,'created':time.time(),'photo_cycle':0,'archive':'pre-v14'}),encoding='utf-8')
    temp.replace(marker)
    return True
