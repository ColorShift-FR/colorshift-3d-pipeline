"""Bounded Wikimedia Commons reference collection. No scraping of commercial image sites."""
import argparse,hashlib,html,io,json,re,time
from pathlib import Path
from urllib.parse import urlencode,urlparse
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'local'/'reference-library.json'
UA='ColorShift-ReferenceCollector/1.0 (https://github.com/ColorShift-FR/colorshift-3d-pipeline)'
API='https://commons.wikimedia.org/w/api.php'
MAX_IMAGE=15*1024*1024
ALLOWED={'https://creativecommons.org/licenses/by/4.0/':'CC-BY-4.0','https://creativecommons.org/licenses/by/3.0/':'CC-BY-3.0','https://creativecommons.org/publicdomain/zero/1.0/':'CC0-1.0'}
def clean(s):
    return ' '.join(html.unescape(re.sub('<[^>]*>',' ',str(s))).split())
def license_id(url):
    p=urlparse(str(url))
    if p.scheme not in ('http','https') or p.hostname not in ('creativecommons.org','www.creativecommons.org'):return None
    return ALLOWED.get('https://creativecommons.org/'+p.path.strip('/')+'/')
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
def slug(s):
    return re.sub('[^a-zA-Z0-9._-]+','-',s).strip('.-') or 'model'
def trusted_url(url,host):
    p=urlparse(url)
    return p.scheme=='https' and p.hostname==host and not p.username and not p.password
def get(url,limit,host):
    if not trusted_url(url,host):raise ValueError('Untrusted URL')
    time.sleep(1.0)
    req=Request(url,headers={'User-Agent':UA,'Accept':'application/json' if host=='commons.wikimedia.org' else 'image/*'})
    with urlopen(req,timeout=45) as response:
        if not trusted_url(response.geturl(),host):raise ValueError('Untrusted redirect')
        b=response.read(limit+1)
    if len(b)>limit:raise ValueError('Download too large')
    return b
def metadata(page,group):
    ii=page.get('imageinfo',[])
    if not ii:return None
    i=ii[0];m=i.get('extmetadata',{})
    value=lambda k:m.get(k,{}).get('value','')
    license_url=clean(value('LicenseUrl'));lic=license_id(license_url)
    author=clean(value('Artist'))
    page_url=i.get('descriptionurl','');url=i.get('thumburl') or i.get('url','')
    if not lic or not author or not trusted_url(page_url,'commons.wikimedia.org') or not trusted_url(url,'upload.wikimedia.org'):return None
    if i.get('mime') not in ('image/jpeg','image/png') or min(i.get('width',0),i.get('height',0))<400:return None
    if not i.get('thumburl') and i.get('size',MAX_IMAGE+1)>MAX_IMAGE:return None
    title=page.get('title','')
    # Exclude obvious detail/interior/diagram files. Metadata is only a weak identity label.
    if re.search(r'\b(interior|dashboard|steering wheel|engine bay|logo|diagram|brochure|scale model|toy car|wheel detail|cockpit|prototype|concept)\b',title,re.I):return None
    pid=page.get('pageid')
    if not isinstance(pid,int) or pid<1:return None
    return {'id':'commons-'+str(pid),'name':group['make']+' '+group['model'],'group':group['category'],'split':group['split'],'author':author,'license':lic,'license_url':license_url,'source_page':page_url,'source_url':i.get('url',''),'download_url':url,'title':title,'credit':clean(value('Credit')),'attribution':clean(value('Attribution')),'identity_status':'CATEGORY_LABEL_UNVERIFIED','camera':'UNKNOWN','rights_status':'LICENSE_METADATA_ONLY','metadata':m}
def pages(category):
    args=dict(action='query',generator='categorymembers',gcmtitle='Category:'+category,gcmtype='file',gcmnamespace=6,gcmlimit=50,prop='imageinfo',iiprop='url|size|mime|extmetadata',iiurlwidth=1024,format='json',formatversion=2,maxlag=5)
    for _ in range(5):
        d=json.loads(get(API+'?'+urlencode(args),12*1024*1024,'commons.wikimedia.org'))
        if 'error' in d:raise RuntimeError('Commons API: '+str(d['error'].get('code','error')))
        yield from d.get('query',{}).get('pages',[])
        if not d.get('continue'):break
        args.update(d['continue'])
def load_catalog(root):
    p=root/'references.json'
    if not p.exists():return {'schema':1,'origin':'COMMONS_PHOTO_REFERENCES','photos':[]}
    data=json.loads(p.read_text(encoding='utf-8-sig'))
    if data.get('schema')!=1 or data.get('origin')!='COMMONS_PHOTO_REFERENCES' or not isinstance(data.get('photos'),list):raise ValueError('Invalid reference catalog')
    return data
def collect(root,per_group=20,groups=None):
    if not 1<=per_group<=100:raise ValueError('Invalid limit')
    groups=groups or json.loads((ROOT/'references'/'commons-starter.json').read_text(encoding='utf-8'))
    root=root.resolve();root.mkdir(parents=True,exist_ok=True)
    catalog=load_catalog(root)
    ids={r['id'] for r in catalog['photos']};hashes={r['sha256'] for r in catalog['photos']}
    failed=0
    for g in groups:
        have=sum(r['group']==g['category'] for r in catalog['photos'])
        print(f"{g['make']} {g['model']} : {have}/{per_group}",flush=True)
        if have>=per_group:continue
        try:
            for page in pages(g['category']):
                if have>=per_group:break
                row=metadata(page,g)
                if not row or row['id'] in ids:continue
                try:
                    b=get(row['download_url'],MAX_IMAGE,'upload.wikimedia.org')
                    with Image.open(io.BytesIO(b)) as im:
                        if im.format not in ('JPEG','PNG') or min(im.size)<200:continue
                        ext='.jpg' if im.format=='JPEG' else '.png';im.verify()
                    h=hashlib.sha256(b).hexdigest()
                    if h in hashes:continue
                    folder=root/'photos'/slug(g['make'])/slug(g['model']);folder.mkdir(parents=True,exist_ok=True)
                    path=folder/(row['id']+ext);tmp=path.with_suffix('.part');tmp.write_bytes(b);tmp.replace(path)
                    row.update(file=path.relative_to(root).as_posix(),sha256=h,downloaded_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
                    catalog['photos'].append(row);save(root/'references.json',catalog)
                    ids.add(row['id']);hashes.add(h);have+=1
                    print(f"  {have}/{per_group}",flush=True)
                except HTTPError as e:
                    if e.code in (429,503):raise
                    failed+=1
                except (OSError,ValueError,Image.DecompressionBombError):failed+=1
        except HTTPError as e:
            if e.code in (429,503):
                print('Limitation du fournisseur : arret, fichiers deja acquis conserves. Relancer ulterieurement.',flush=True);break
            failed+=1
        except (URLError,RuntimeError,ValueError) as e:
            failed+=1;print('Categorie non disponible : '+type(e).__name__,flush=True)
    save(root/'references.json',catalog)
    print(f"PHOTOS : {len(catalog['photos'])} | incidents de collecte : {failed}",flush=True)
    print('CHEMIN : '+str(root),flush=True)
    return catalog
def select_folder():
    from tkinter import Tk,filedialog
    root=Tk();root.withdraw();root.attributes('-topmost',True)
    try:return filedialog.askdirectory(title='Choisir le dossier ColorShift-References')
    finally:root.destroy()
def register(root):
    data=load_catalog(root)
    if not data['photos']:raise ValueError('No references collected')
    print('Les licences annoncees ne garantissent pas tous les droits ni la confidentialite. Verifier notamment personnes, plaques, identites et droits tiers. Les photos sont non calibrees ; elles servent seulement a une observation experimentale.')
    if input('Corpus verifie pour apprentissage et usage vise ? Taper OUI pour activer : ').strip()!='OUI':
        print('Non active. Les fichiers restent disponibles.');return 2
    save(CONFIG,{'schema':1,'root':str(root.resolve()),'approved_for_observation':True})
    print('Dossier actif : '+str(root.resolve()),flush=True);return 0
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['download','register']);p.add_argument('--root',type=Path);p.add_argument('--per-group',type=int,default=20);a=p.parse_args()
    if a.action=='download':
        root=a.root or Path.home()/'Downloads'/'ColorShift-References'
        collect(root,a.per_group)
        return 0
    chosen=str(a.root) if a.root else select_folder()
    if not chosen:return 2
    return register(Path(chosen))
if __name__=='__main__':raise SystemExit(main())
