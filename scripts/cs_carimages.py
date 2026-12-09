"""CarImages rights-index and bounded, local reference acquisition.
The manifest is metadata only. File-level Commons rights are checked again.
No API keys, no remote training assets, no fabricated camera poses.
"""
import argparse,csv,hashlib,io,json,re,shutil,sqlite3,time,unicodedata
from pathlib import Path
from urllib.parse import urlparse,unquote,urlencode
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
from PIL import Image,ImageOps
from cs_reference_download import license_id,metadata,query,get,MAX_IMAGE,save,sha,UA,CONFIG,load_catalog,default_library
from cs_web_quality import inspect_image,near_duplicate
ROOT=Path(__file__).resolve().parents[1]
HOME=ROOT/'local'/'carimages'
DB=HOME/'index.sqlite'
CSV=HOME/'carimages-rights.csv'
SNAPSHOT='affd7bfeb2ac3a46b0122a372eedc02da37cc392'
MANIFEST_URL='https://huggingface.co/datasets/carimages/carimages-rights/resolve/'+SNAPSHOT+'/carimages-rights.csv'
DOI='https://doi.org/10.5281/zenodo.21683771'
MAX_CSV=120*1024**2
MAX_CANDIDATES=12
MIN_FREE=5*1024**3

def key(s):
    s=unicodedata.normalize('NFKD',str(s).casefold())
    return ' '.join(re.findall(r'[a-z0-9]+',''.join(c for c in s if not unicodedata.combining(c))))
def group_from_url(url):
    p=urlparse(url)
    if p.scheme!='https' or p.hostname not in ('carimages.org','www.carimages.org') or p.username or p.password:return None
    parts=[unquote(x) for x in p.path.strip('/').split('/')]
    if len(parts) not in (3,4) or parts[0]!='cars' or any(not re.fullmatch(r'[a-zA-Z0-9_-]+',s) for s in parts[1:]):return None
    return '/'.join(parts[1:])
def admissible(r):
    try:
        g=group_from_url(r['carimages_url'])
        lic=license_id(r['license_url'])
        if not g or not lic or lic.startswith('CC-BY-SA-'):return None
        if str(r['share_alike'])!='0' or str(r['allows_derivatives'])!='1':return None
        if str(r['attribution_required']) not in ('0','1'):return None
        if str(r['attribution_required'])=='1' and not r['creator_name'].strip():return None
        src=urlparse(r['source_page_url'])
        if src.scheme!='https' or src.hostname!='commons.wikimedia.org' or src.username or src.password:return None
        if min(int(r['width']),int(r['height']))<480 or max(int(r['width']),int(r['height']))<800:return None
        ident=str(int(r['photo_id']))
        filename=r['source_filename'].strip()
        if not filename or len(filename)>400:return None
        return (ident,g,key(g),filename,lic,r['license_url'],r['creator_name'],r['credit_text'],r['source_page_url'],r['carimages_url'],int(r['width']),int(r['height']))
    except (KeyError,ValueError,TypeError):return None
def download_manifest(path=CSV):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file():return path
    if shutil.disk_usage(path.parent).free<MIN_FREE:raise OSError('Insufficient disk space')
    temp=path.with_suffix('.part')
    try:
        with urlopen(Request(MANIFEST_URL,headers={'User-Agent':UA}),timeout=60) as response,temp.open('wb') as out:
            total=0
            while True:
                block=response.read(1024**2)
                if not block:break
                total+=len(block)
                if total>MAX_CSV:raise ValueError('Manifest too large')
                out.write(block)
                if total//(10*1024**2)!=(total-len(block))//(10*1024**2):print(f'Index CarImages : {total/1024**2:.0f} Mio',flush=True)
        if total<1000:raise ValueError('Incomplete manifest')
        temp.replace(path)
    finally:temp.unlink(missing_ok=True)
    return path
def import_index(path=CSV,db=DB):
    db.parent.mkdir(parents=True,exist_ok=True)
    tmp=db.with_suffix('.tmp.sqlite');tmp.unlink(missing_ok=True)
    con=sqlite3.connect(tmp)
    total=0
    try:
        con.execute('CREATE TABLE photos (id TEXT PRIMARY KEY, group_id TEXT, search_key TEXT, filename TEXT, license TEXT, license_url TEXT, author TEXT, credit TEXT, source_page TEXT, catalog_url TEXT, width INTEGER, height INTEGER)')
        with path.open('r',encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            fields={'photo_id','source_filename','source_page_url','carimages_url','license_url','share_alike','allows_derivatives','attribution_required','creator_name','credit_text','width','height'}
            if not fields<=set(reader.fieldnames or []):raise ValueError('Unexpected CarImages manifest schema')
            for r in reader:
                total+=1
                item=admissible(r)
                if item:con.execute('INSERT OR IGNORE INTO photos VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',item)
        con.execute('CREATE INDEX group_lookup ON photos(search_key)')
        count=con.execute('SELECT COUNT(*) FROM photos').fetchone()[0]
        if not count:raise ValueError('No eligible records in manifest')
        con.commit()
    finally:con.close()
    tmp.replace(db)
    return {'rows':total,'eligible':count,'snapshot':SNAPSHOT,'sha256':sha(path),'source':DOI}
def initialize():
    if DB.is_file():return
    try:
        print('Import du manifeste CarImages (metadonnees, pas les photos)...',flush=True)
        report=import_index(download_manifest())
        save(HOME/'index-report.json',report);print(json.dumps(report),flush=True)
    except (OSError,ValueError,sqlite3.Error) as e:
        print('Index CarImages indisponible : '+str(e),flush=True)
        raise
def groups(name,db=DB):
    q=key(name)
    if not q:return []
    with sqlite3.connect(db) as con:
        rows=con.execute('SELECT group_id, search_key, COUNT(*) FROM photos WHERE search_key=? OR search_key LIKE ? GROUP BY group_id, search_key ORDER BY COUNT(*) DESC LIMIT 25',(q,q+' %')).fetchall()
    return rows
def records(group,db=DB):
    with sqlite3.connect(db) as con:
        con.row_factory=sqlite3.Row
        return [dict(r) for r in con.execute('SELECT * FROM photos WHERE group_id=? ORDER BY width*height DESC,id LIMIT 80',(group,))]
def old_ids():
    # Respect user deletions from the earlier Commons library; never restore them.
    roots=[default_library()]
    if CONFIG.is_file():
        cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
        if cfg.get('root'):roots.append(Path(cfg['root']))
    blocked=set()
    for root in set(roots):
        if not root.is_dir():continue
        for r in load_catalog(root)['photos']:
            p=(root/r['file']).resolve()
            if not p.is_relative_to(root.resolve()) or not p.is_file():blocked.add(r['id'])
        ex=root/'excluded.txt'
        if ex.is_file():blocked.update(ex.read_text(encoding='utf-8-sig').splitlines())
    return blocked
def live_metadata(filename,group):
    title=filename if filename.startswith('File:') else 'File:'+filename
    d=query(dict(titles=title,redirects=1,prop='imageinfo',iiprop='url|size|mime|extmetadata',iiurlwidth=1024,iiextmetadatafilter='LicenseUrl|LicenseShortName|Artist|Credit|Attribution|Restrictions|Copyrighted'))
    pages=d.get('query',{}).get('pages',[])
    if len(pages)!=1:return None
    parts=group.split('/')
    return metadata(pages[0],{'make':parts[0],'model':' '.join(parts[1:]),'category':group,'split':'train'})
def cache_candidate(row,group,detector,blocked,seen):
    meta=live_metadata(row['filename'],group)
    if not meta or meta['id'] in blocked or meta['license'].startswith('CC-BY-SA-'):return None
    if row.get('license') and meta['license']!=row['license']:return None
    ident=meta['id']
    folder=HOME/'cache';folder.mkdir(parents=True,exist_ok=True)
    old=folder/(ident+'.json')
    if old.is_file():
        prior=json.loads(old.read_text(encoding='utf-8'))
        p=(folder/prior['file']).resolve()
        if not p.is_relative_to(folder.resolve()) or not p.is_file() or sha(p)!=prior['sha256']:return None
        if prior.get('group')!=group or prior.get('license')!=meta['license']:return None
        raw=None
    else:
        if shutil.disk_usage(folder).free<MIN_FREE:raise OSError('Insufficient disk space')
        raw=get(meta['download_url'],MAX_IMAGE,'upload.wikimedia.org')
        with Image.open(io.BytesIO(raw)) as im:
            ok,reason,quality=inspect_image(im)
            fmt=im.format
        if not ok or fmt not in ('JPEG','PNG'):return None
        if any(near_duplicate(quality['dhash'],h) for h in seen):return None
        p=folder/(ident+('.jpg' if fmt=='JPEG' else '.png'))
        tmp=p.with_suffix('.part');tmp.write_bytes(raw);tmp.replace(p)
        prior={'file':p.name,'sha256':sha(p),'quality':quality,'group':group}
    if any(near_duplicate(prior['quality']['dhash'],h) for h in seen):return None
    if not detector.inspect([p])[0][0]:
        if raw is not None:p.unlink(missing_ok=True)
        return None
    prior.update(meta,group=group,file=p.name,sha256=sha(p),camera='UNKNOWN',catalog_url=row.get('catalog_url',''),manifest_doi=DOI)
    save(old,prior)
    return {'path':str(p),'meta':prior}
def choose_group(name,ask=input):
    found=groups(name)
    if not found:return None
    print('Groupes CarImages (marque / modele / generation) :')
    for i,(g,_,n) in enumerate(found,1):print(f'{i}. {g} — {n} candidates')
    selected=ask('Choisir la generation exacte (numero, vide = ignorer) : ').strip()
    if not selected.isdecimal() or not 1<=int(selected)<=len(found):return None
    return found[int(selected)-1][0]
def confirm_candidate(candidate):
    # A catalogue label and an object detector do not verify identity/trim.
    import tkinter as tk
    from PIL import ImageTk
    result=[False]
    app=tk.Tk();app.title('ColorShift - reference candidate')
    with Image.open(candidate['path']) as im:
        im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((750,480))
        photo=ImageTk.PhotoImage(im)
    label=tk.Label(app,image=photo);label.image=photo;label.pack()
    m=candidate['meta']
    tk.Label(app,text=m['group']+' | '+m['license']+' | '+m['author'],wraplength=730).pack()
    tk.Label(app,text='Confirmer le vehicule exact, sa variante, et les droits des tiers pour cet usage. Angle non annote.',wraplength=730).pack()
    def yes():result[0]=True;app.destroy()
    tk.Button(app,text='Utiliser cette reference',command=yes).pack(side='left',padx=15,pady=10)
    tk.Button(app,text='Ignorer',command=app.destroy).pack(side='right',padx=15,pady=10)
    app.mainloop()
    return result[0]
def collect_for(name,limit=4,group=None,confirm=confirm_candidate):
    if not 1<=limit<=4:raise ValueError('Reference limit')
    initialize()
    group=group or choose_group(name)
    if not group:return []
    from cs_cleanup_detector import VehicleDetector
    detector=VehicleDetector();blocked=old_ids();seen=[];accepted=[]
    for row in records(group)[:MAX_CANDIDATES]:
        if len(accepted)>=limit:break
        try:candidate=cache_candidate(row,group,detector,blocked,seen)
        except HTTPError as e:
            if e.code in (429,503):print('Limitation Commons : collecte arretee.',flush=True);break
            continue
        except (OSError,ValueError,RuntimeError) as e:
            print('Collecte reportee : '+type(e).__name__,flush=True);break
        if not candidate:continue
        seen.append(candidate['meta']['quality']['dhash'])
        if confirm(candidate):accepted.append(candidate)
    return accepted

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',type=Path);p.add_argument('--vehicle');a=p.parse_args()
    if a.csv:
        report=import_index(a.csv);save(HOME/'index-report.json',report);print(json.dumps(report))
    else:initialize()
    if a.vehicle:
        refs=collect_for(a.vehicle)
        print(f'{len(refs)} references confirmees. Les images et credits restent locaux.')
    return 0
if __name__=='__main__':raise SystemExit(main())
