"""CarImages rights-index and bounded, local reference acquisition.
The manifest is metadata only. File-level Commons rights are checked again.
No API keys, no remote training assets, no fabricated camera poses.
"""
import argparse,csv,hashlib,io,json,re,shutil,sqlite3,time,unicodedata,os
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
def live_metadata(filename,group,stats=None,training=False):
    title=filename if filename.startswith('File:') else 'File:'+filename
    d=query(dict(titles=title,redirects=1,iilocalonly=1,prop='imageinfo',iiprop='url|size|mime|extmetadata',iiurlwidth=3072 if training else 1024,iiextmetadatafilter='LicenseUrl|LicenseShortName|Artist|Credit|Attribution|Restrictions|Copyrighted'))
    pages=d.get('query',{}).get('pages',[])
    if len(pages)!=1:
        if stats is not None:stats['missing_or_ambiguous_file']+=1
        return None
    parts=group.split('/')
    return metadata(pages[0],{'make':parts[0],'model':' '.join(parts[1:]),'category':group,'split':'train'},stats,training=training)
# Wikimedia thumbnails may be encoded differently from the original MIME type.
# Preserve the actual encoded bytes and record their decoded format.
def photo_extension(image,training=False):
    formats={'JPEG':'.jpg','PNG':'.png'}
    if training:formats.update({'WEBP':'.webp','AVIF':'.avif'})
    # MPO is a set of JPEG views; use its primary image only, never treat
    # the secondary frames as independently calibrated photographs.
    if training and image.format=='MPO':return '.mpo'
    if getattr(image,'n_frames',1)!=1:return None
    return formats.get(image.format)

def cache_candidate(row,group,detector,blocked,seen,cache_root=None,training=False,stats=None):
    def reject(reason):
        if stats is not None:stats[reason]+=1
        return None
    meta=live_metadata(row['filename'],group,stats,training=training)
    if not meta:return None
    if meta['id'] in blocked:return reject('previously_excluded')
    if meta['license'].startswith('CC-BY-SA-'):return reject('sharealike_excluded')
    if row.get('license') and meta['license']!=row['license']:return reject('license_changed')
    ident=meta['id']
    folder=cache_root if cache_root is not None else HOME/'cache';folder.mkdir(parents=True,exist_ok=True)
    old=folder/(ident+'.json')
    if old.is_file():
        prior=json.loads(old.read_text(encoding='utf-8'))
        p=(folder/prior['file']).resolve()
        if not p.is_relative_to(folder.resolve()) or not p.is_file() or sha(p)!=prior['sha256']:return reject('cached_file_missing_or_changed')
        if prior.get('group')!=group or prior.get('license')!=meta['license']:return reject('cache_identity_or_license_changed')
        raw=None
    else:
        if shutil.disk_usage(folder).free<MIN_FREE:raise OSError('Insufficient disk space')
        raw=get(meta['download_url'],MAX_IMAGE,'upload.wikimedia.org')
        try:
            with Image.open(io.BytesIO(raw)) as im:
                ok,reason,quality=inspect_image(im,training=training)
                fmt=im.format
                extension=photo_extension(im,training=training)
        except (OSError,ValueError,Image.DecompressionBombError):return reject('invalid_image')
        if not ok:return reject(reason)
        if extension is None:return reject('invalid_format_'+str(fmt or 'unknown').lower())
        if any(near_duplicate(quality['dhash'],h) for h in seen):return reject('duplicate_image')
        p=folder/(ident+extension)
        tmp=p.with_suffix('.part');tmp.write_bytes(raw);tmp.replace(p)
        prior={'file':p.name,'sha256':sha(p),'quality':quality,'group':group,'decoded_format':fmt}
    if any(near_duplicate(prior['quality']['dhash'],h) for h in seen):return reject('duplicate_image')
    decision=detector.inspect([p])[0]
    if not decision[0]:
        if raw is not None:p.unlink(missing_ok=True)
        return reject(decision[1])
    prior.update(meta,group=group,file=p.name,sha256=sha(p),camera='UNKNOWN',catalog_url=row.get('catalog_url',''),manifest_doi=DOI if row.get('catalog_url') else None,provider=row.get('provider','CarImages'),provider_reference=row.get('provider_reference'),catalog_photo_id=str(row.get('id','')))
    save(old,prior)
    return {'path':str(p),'meta':prior}
def choose_group(name,ask=input):
    found=groups(name)
    if not found:return None
    if len(found)==1 and found[0][1]==key(name):return found[0][0]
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
def json_endpoint(url,host):
    # No key or reference photo is sent; only the requested public model name.
    p=urlparse(url)
    if p.scheme!='https' or p.hostname!=host or p.username or p.password:raise ValueError('Untrusted endpoint')
    time.sleep(1)
    try:
        with urlopen(Request(url,headers={'User-Agent':UA,'Accept':'application/json'}),timeout=20) as response:
            if urlparse(response.geturl()).hostname!=host:raise ValueError('Untrusted redirect')
            raw=response.read(2*1024**2+1)
        if len(raw)>2*1024**2:raise ValueError('Provider response too large')
        result=json.loads(raw)
        if not isinstance(result,dict):raise ValueError('Invalid provider JSON')
        return result
    except (OSError,ValueError,RuntimeError) as exc:
        # Keep the failing stage for local diagnostics without changing the
        # exception type (notably HTTPError and its Retry-After header).
        exc.provider_host=host
        raise

def provider_error_detail(exc):
    host=getattr(exc,'provider_host','Wikidata/direct')
    reason=getattr(exc,'reason',exc)
    if isinstance(exc,HTTPError):reason=f'HTTP {exc.code}: {reason}'
    detail=' '.join(str(reason).split())[:300]
    return f'{host} | {type(exc).__name__} | {detail}'
WIKIDATA_API='https://www.wikidata.org/w/api.php'
VEHICLE_CLASSES={'Q3231690','Q59773381','Q29048322'}

def wikidata_query(**params):
    result=json_endpoint(WIKIDATA_API+'?'+urlencode({**params,'format':'json','maxlag':5}),'www.wikidata.org')
    if 'error' in result:raise RuntimeError('Wikidata API: '+str(result['error'].get('code','unknown')))
    return result

def claim_values(entity,prop):
    claims=entity.get('claims',{}).get(prop,[])
    claims=sorted(claims,key=lambda c:c.get('rank')=='preferred',reverse=True)
    return [c.get('mainsnak',{}).get('datavalue',{}).get('value') for c in claims if c.get('rank')!='deprecated']

def wikidata_photo(make,model,year=None):
    """Conservative equivalent of the hosted CarAPI image resolver.
    Exact normalized model name, vehicle class, unique entity and a real P18.
    No claim of verified generation, camera or identity.
    """
    name=' '.join((make.strip(),model.strip())).strip()
    if not make.strip() or not model.strip() or len(name)>160:return None
    # Do not silently substitute another model year.
    if year:return None
    found=wikidata_query(action='wbsearchentities',search=name,language='en',type='item',limit=10)
    if not isinstance(found.get('search'),list):raise ValueError('Invalid Wikidata search response')
    ids=list(dict.fromkeys(r['id'] for r in found['search'] if re.fullmatch(r'Q[1-9][0-9]*',str(r.get('id','')))))
    if not ids:return None
    result=wikidata_query(action='wbgetentities',ids='|'.join(ids),props='labels|aliases|claims',languages='en|fr')
    entities=result.get('entities')
    if not isinstance(entities,dict):raise ValueError('Invalid Wikidata entity response')
    matches=[]
    for ident,entity in entities.items():
        labels=[v.get('value','') for v in entity.get('labels',{}).values()]
        aliases=[v.get('value','') for vs in entity.get('aliases',{}).values() for v in vs]
        if key(name) not in {key(x) for x in labels+aliases}:continue
        classes={v.get('id') for prop in ('P31','P279') for v in claim_values(entity,prop) if isinstance(v,dict)}
        if not classes&VEHICLE_CLASSES:continue
        matches.append((ident,entity))
    if len(matches)!=1:return None
    ident,entity=matches[0]
    filename=next((v for v in claim_values(entity,'P18') if isinstance(v,str) and v.lower().endswith(('.jpg','.jpeg','.png'))),None)
    if not filename:return None
    return {'filename':filename,'provider':'Wikidata/direct','provider_reference':ident}

# Compatibility for scripts and callers using the former function name.
def carapi_photo(make,model,year=None):
    return wikidata_photo(make,model,year)

def fallback_candidate(make,model,year,detector,blocked,seen,group=None):
    row=carapi_photo(make,model,year)
    if not row:return None
    group=group or '/'.join([key(make).replace(' ','-'),key(model).replace(' ','-')])
    return cache_candidate(row,group,detector,blocked,seen)
def mark_confirmed(candidate,name):
    m=candidate['meta']
    m['confirmed_for']=key(name)
    m['confirmed_sha256']=m['sha256']
    m['identity_status']='USER_CONFIRMED_REFERENCE'
    save(HOME/'cache'/(m['id']+'.json'),m)
    return candidate
def collect_for(name,limit=4,group=None,confirm=confirm_candidate,allow_fallback=True):
    if not 1<=limit<=4:raise ValueError('Reference limit')
    try:
        initialize()
        group=group or choose_group(name)
    except (OSError,ValueError,sqlite3.Error) as e:
        print('Index indisponible : '+type(e).__name__,flush=True)
        group=None
    from cs_cleanup_detector import VehicleDetector
    detector=VehicleDetector();blocked=old_ids();seen=[];accepted=[]
    limited=False
    # Prefer CarAPI for the first reference; the user's confirmation still applies.
    if allow_fallback:
        if group:
            parts=group.split('/');make=parts[0].replace('-',' ');model=' '.join(x.replace('-',' ') for x in parts[1:])
        else:
            make=input('Marque exacte pour Wikidata : ').strip();model=input('Modele/generation exacts : ').strip()
        if make and model:
            try:
                print('Source prioritaire : Wikidata direct',flush=True)
                candidate=fallback_candidate(make,model,None,detector,blocked,seen,group=group)
                if candidate:
                    seen.append(candidate['meta']['quality']['dhash'])
                    if confirm(candidate):accepted.append(mark_confirmed(candidate,name))
            except HTTPError as e:
                if e.code in (429,503):
                    print('Limitation du fournisseur : collecte arretee.',flush=True);limited=True
            except (OSError,ValueError,RuntimeError) as e:
                print('Wikidata indisponible : '+provider_error_detail(e),flush=True)
    for row in records(group)[:MAX_CANDIDATES] if group and not limited else []:
        if len(accepted)>=limit:break
        try:candidate=cache_candidate(row,group,detector,blocked,seen)
        except HTTPError as e:
            if e.code in (429,503):print('Limitation Commons : collecte arretee.',flush=True);break
            continue
        except (OSError,ValueError,RuntimeError) as e:
            print('Collecte reportee : '+type(e).__name__,flush=True);break
        if not candidate:continue
        seen.append(candidate['meta']['quality']['dhash'])
        if confirm(candidate):accepted.append(mark_confirmed(candidate,name))
    return accepted

def associate_sample(sample_id):
    """Attach confirmed, licensed references only to a named TRAIN sample."""
    from cs_dataset import load_manifest,safe_path,digest
    from cs_v3_catalog import MANIFEST
    lock=ROOT/'local'/'worker.json'
    lock.parent.mkdir(parents=True,exist_ok=True)
    try:
        with lock.open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'script':str(Path(__file__).resolve()),'mode':'carimages-link'},f)
    except FileExistsError:print('Arreter ColorShift avant de modifier le corpus.');return 2
    try:
        data=load_manifest(MANIFEST)
        row=next((r for r in data['samples'] if r['id']==sample_id and r['split']=='train' and r.get('identity_verified') is not False),None)
        if row is None:print('Exemple TRAIN identifie et valide requis.');return 2
        print('Association uniquement avec la meme generation et variante du maillage : '+row['name'])
        if input('Confirmer cette association de donnees pour apprentissage ? OUI : ').strip().upper()!='OUI':return 2
        already=row.get('external_references',[])
        if len(already)>=4:print('Quatre references supplementaires deja associees.');return 0
        items=collect_for(row['name'],4-len(already))
        folder=(MANIFEST.parent/row['id']/'carimages').resolve()
        if not folder.is_relative_to(MANIFEST.parent.resolve()):raise ValueError('Invalid sample folder')
        folder.mkdir(parents=True,exist_ok=True)
        seen={x['sha256'] for r in data['samples'] for x in r.get('external_references',[])}
        for r in data['samples']:
            for rel in r.get('reference_images',[]):seen.add(digest(safe_path(MANIFEST.parent,rel)))
        linked=list(already)
        for candidate in items:
            meta=candidate['meta'];src=Path(candidate['path'])
            h=digest(src)
            if h in seen or h!=meta['confirmed_sha256'] or meta['confirmed_for']!=key(row['name']):continue
            if len(linked)>=4:break
            dest=folder/(meta['id']+src.suffix.lower())
            if not dest.is_file():shutil.copyfile(src,dest)
            if digest(dest)!=h:raise ValueError('Conflicting cached reference')
            linked.append({'path':dest.relative_to(MANIFEST.parent).as_posix(),'sha256':h,'license':meta['license'],'license_url':meta['license_url'],'author':meta['author'],'source_page':meta['source_page'],'credit':meta.get('credit'),'attribution':meta.get('attribution'),'provider':meta.get('provider'),'paired_identity_confirmed':True,'camera':'UNKNOWN'})
            seen.add(h)
        row['external_references']=linked
        save(MANIFEST,data)
        print(f'{len(linked)} references supplementaires associees. Le prochain entrainement V4 utilisera ce corpus.')
        return 0
    finally:lock.unlink(missing_ok=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',type=Path);p.add_argument('--vehicle');p.add_argument('--sample');p.add_argument('--interactive',action='store_true');a=p.parse_args()
    if a.csv:
        report=import_index(a.csv);save(HOME/'index-report.json',report);print(json.dumps(report))
    else:initialize()
    if a.sample:return associate_sample(a.sample)
    if a.interactive and not a.vehicle:
        mode=input('Index pret. [1 = chercher des photos, 2 = associer a un exemple TRAIN identifie, Entree = terminer] : ').strip()
        if mode=='1':a.vehicle=input('Marque modele generation : ').strip()
        if mode=='2':
            from cs_v3_catalog import MANIFEST
            if not MANIFEST.is_file():print('Corpus reel absent.');return 2
            rows=[r for r in json.loads(MANIFEST.read_text(encoding='utf-8-sig'))['samples'] if r['split']=='train' and r.get('identity_verified') is not False]
            for i,r in enumerate(rows,1):print(f"{i}. {r['name']}")
            c=input('Numero du vehicule identifie : ').strip()
            if c.isdecimal() and 1<=int(c)<=len(rows):return associate_sample(rows[int(c)-1]['id'])
    if a.vehicle:
        refs=collect_for(a.vehicle)
        print(f'{len(refs)} references confirmees. Les images et credits restent locaux.')
    return 0
if __name__=='__main__':raise SystemExit(main())
