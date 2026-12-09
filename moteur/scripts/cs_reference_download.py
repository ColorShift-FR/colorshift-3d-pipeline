"""Bounded Wikimedia Commons reference collection. No scraping of commercial image sites."""
import argparse,hashlib,html,io,json,re,time
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode,urlparse,urlunparse,quote,urljoin
from urllib.request import Request,urlopen,build_opener,HTTPRedirectHandler
from urllib.error import HTTPError,URLError
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'local'/'reference-library.json'
UA='ColorShift-ReferenceCollector/1.0 (https://github.com/ColorShift-FR/colorshift-3d-pipeline)'
API='https://commons.wikimedia.org/w/api.php'
MAX_IMAGE=15*1024*1024
ALLOWED={'https://creativecommons.org/publicdomain/zero/1.0/':'CC0-1.0'}
for version in ('1.0','2.0','2.5','3.0','4.0'):
    for kind in ('by','by-sa'):
        ALLOWED[f'https://creativecommons.org/licenses/{kind}/{version}/']='CC-'+kind.upper()+'-'+version
def clean(s):
    return ' '.join(html.unescape(re.sub('<[^>]*>',' ',str(s))).split())
def license_id(url):
    p=urlparse(str(url))
    if p.scheme not in ('http','https') or p.hostname not in ('creativecommons.org','www.creativecommons.org'):return None
    parts=p.path.strip('/').split('/')
    if len(parts)==4 and (parts[-1]=='legalcode' or parts[-1].startswith('deed.')):parts=parts[:-1]
    return ALLOWED.get('https://creativecommons.org/'+'/'.join(parts)+'/')
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
def slug(s):
    return re.sub('[^a-zA-Z0-9._-]+','-',s).strip('.-') or 'model'
def trusted_url(url,host):
    try:
        if not isinstance(url,str) or not url or any(ord(c)<32 or c=='\\' for c in url):return False
        p=urlparse(url)
        return p.scheme=='https' and p.hostname==host and not p.username and not p.password and p.port in (None,443)
    except ValueError:return False

def normalized_url(value,host):
    """Only upgrade HTTP/protocol-relative links on the exact allowed host."""
    if not isinstance(value,str):return None
    s=value.strip()
    if any(ord(c)<32 or c=='\\' for c in s):return None
    if s.startswith('//'):s='https:'+s
    elif s.lower().startswith('http://'):s='https://'+s[7:]
    if not trusted_url(s,host):return None
    return s

def url_kind(value):
    """Log the origin category, not full URLs or query strings."""
    if not isinstance(value,str) or not value.strip():return 'missing'
    try:
        p=urlparse(value.strip())
        if p.hostname in ('commons.wikimedia.org','upload.wikimedia.org'):
            return ('relative' if not p.scheme else p.scheme if p.scheme in ('http','https') else 'other_scheme')+'_'+('commons' if p.hostname=='commons.wikimedia.org' else 'upload')
        return 'unexpected_origin'
    except ValueError:return 'malformed'

class SafeRedirect(HTTPRedirectHandler):
    def __init__(self,hosts):self.hosts=hosts
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        dest=urljoin(req.full_url,newurl)
        if not any(trusted_url(dest,h) for h in self.hosts):raise ValueError('Untrusted redirect')
        return super().redirect_request(req,fp,code,msg,headers,dest)

def get(url,limit,host):
    if not trusted_url(url,host):raise ValueError('Untrusted URL')
    time.sleep(1.0)
    req=Request(url,headers={'User-Agent':UA,'Accept':'application/json' if host=='commons.wikimedia.org' else 'image/*'})
    with build_opener(SafeRedirect({host})).open(req,timeout=45) as response:
        if not trusted_url(response.geturl(),host):raise ValueError('Untrusted redirect')
        b=response.read(limit+1)
    if len(b)>limit:raise ValueError('Download too large')
    return b
def metadata(page,group,stats=None,training=False):
    def reject(reason):
        if stats is not None:stats[reason]+=1
        return None
    ii=page.get('imageinfo',[])
    if not ii:return reject('missing_imageinfo')
    i=ii[0];m=i.get('extmetadata',{})
    value=lambda k:m.get(k,{}).get('value','')
    license_url=clean(value('LicenseUrl'));lic=license_id(license_url)
    author=clean(value('Artist'))
    raw_page=i.get('descriptionurl','');raw_thumb=i.get('thumburl','');raw_original=i.get('url','')
    page_url=normalized_url(raw_page,'commons.wikimedia.org')
    original=normalized_url(raw_original,'upload.wikimedia.org')
    thumb=normalized_url(raw_thumb,'upload.wikimedia.org')
    url=thumb or original
    if not lic:return reject('license_excluded_or_missing')
    if not author:return reject('author_missing')
    # A missing/nonstandard description URL does not prevent identifying the
    # Commons file: the authoritative API page id supplies a safe permalink.
    pid=page.get('pageid')
    if not isinstance(pid,int) or pid<1:return reject('missing_pageid')
    if not page_url:page_url='https://commons.wikimedia.org/?curid='+str(pid)
    if not url:
        return reject('untrusted_download_url_thumb_'+url_kind(raw_thumb)+'_original_'+url_kind(raw_original))
    if value('Restrictions') not in (None,'',[],{}) and str(value('Restrictions')).strip():return reject('additional_restrictions')
    if i.get('mime') not in ('image/jpeg','image/png') or min(i.get('width',0),i.get('height',0))<(280 if training else 400):return reject('format_or_size')
    if not thumb and i.get('size',MAX_IMAGE+1)>MAX_IMAGE:return reject('file_too_large')
    title=page.get('title','')
    # Exclude obvious detail/interior/diagram files. Metadata is only a weak identity label.
    if re.search(r'\b(interior|dashboard|steering wheel|engine bay|logo|diagram|brochure|scale model|toy car|wheel detail|cockpit|prototype|concept)\b',title,re.I):return reject('detail_or_nonproduction')
    pid=page.get('pageid')
    if not isinstance(pid,int) or pid<1:return reject('missing_pageid')
    return {'id':'commons-'+str(pid),'name':group['make']+' '+group['model'],'group':group['category'],'split':group['split'],'author':author,'license':lic,'license_url':license_url,'source_page':page_url,'source_url':original or url,'download_url':url,'title':title,'credit':clean(value('Credit')),'attribution':clean(value('Attribution')),'identity_status':'CATEGORY_LABEL_UNVERIFIED','camera':'UNKNOWN','rights_status':'SHAREALIKE_REVIEW_REQUIRED' if lic.startswith('CC-BY-SA-') else 'LICENSE_METADATA_ONLY','metadata':m}
def query(args):
    args={**args,'action':'query','format':'json','formatversion':2,'maxlag':5}
    d=json.loads(get(API+'?'+urlencode(args),12*1024*1024,'commons.wikimedia.org'))
    if 'error' in d:raise RuntimeError('Commons API: '+str(d['error'].get('code','error')))
    return d

def pages(category):
    args=dict(generator='categorymembers',gcmtitle='Category:'+category,gcmtype='file',gcmnamespace=6,gcmlimit=25,prop='imageinfo',iiprop='url|size|mime|extmetadata',iiurlwidth=1024,iiextmetadatafilter='LicenseUrl|LicenseShortName|Artist|Credit|Attribution|Restrictions|Copyrighted')
    for _ in range(12):
        data=query(args)
        yield from data.get('query',{}).get('pages',[])
        if not data.get('continue'):break
        args.update(data['continue'])

def subcategories(category):
    args=dict(list='categorymembers',cmtitle='Category:'+category,cmtype='subcat',cmnamespace=14,cmlimit=100)
    for _ in range(2):
        data=query(args)
        for item in data.get('query',{}).get('categorymembers',[]):
            title=item.get('title','')
            if title.startswith('Category:'):yield title[len('Category:'):]
        if not data.get('continue'):break
        args.update(data['continue'])

def child_allowed(parent,child):
    norm=lambda s:' '.join(re.findall(r'[a-z0-9]+',s.casefold()))
    if norm(parent) not in norm(child):return False
    return not re.search(r'\b(interiors?|details?|engines?|logos?|brochures?|diagrams?|concepts?|prototypes?|toys?|miniatures?|models|racing|rally|competition cars|accidents?|wheels?|chassis)\b',child,re.I)

def category_tree(group):
    # Explicit, generation-specific variants first, then conservative descendants.
    queue=[(c,0) for c in [group['category']]+group.get('additional_categories',[])]
    visited=set()
    while queue and len(visited)<12:
        category,depth=queue.pop(0)
        if category in visited:continue
        visited.add(category);yield category
        if depth<2:
            queue.extend((child,depth+1) for child in subcategories(category) if child_allowed(category,child) and child not in visited)

def group_pages(group,stats):
    for category in category_tree(group):
        stats['categories_scanned']+=1
        print('  Categorie : '+category,flush=True)
        for page in pages(category):
            stats['files_examined']+=1
            yield page,category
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
    failed=0;limited=False;diagnostics=[]
    for g in groups:
        stats=Counter();before=0
        have=sum(r['group']==g['category'] for r in catalog['photos'])
        print(f"{g['make']} {g['model']} : {have}/{per_group}",flush=True)
        before=have
        if have>=per_group:continue
        try:
            for page,category in group_pages(g,stats):
                if have>=per_group:break
                row=metadata(page,g,stats)
                if not row:continue
                if row['id'] in ids:stats['duplicate_id']+=1;continue
                row['source_category']=category
                try:
                    b=get(row['download_url'],MAX_IMAGE,'upload.wikimedia.org')
                    with Image.open(io.BytesIO(b)) as im:
                        if im.format not in ('JPEG','PNG') or min(im.size)<200:continue
                        ext='.jpg' if im.format=='JPEG' else '.png';im.verify()
                    h=hashlib.sha256(b).hexdigest()
                    if h in hashes:stats['duplicate_hash']+=1;continue
                    folder=root/'photos'/slug(g['make'])/slug(g['model']);folder.mkdir(parents=True,exist_ok=True)
                    path=folder/(row['id']+ext);tmp=path.with_suffix('.part');tmp.write_bytes(b);tmp.replace(path)
                    row.update(file=path.relative_to(root).as_posix(),sha256=h,downloaded_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
                    catalog['photos'].append(row);save(root/'references.json',catalog)
                    ids.add(row['id']);hashes.add(h);have+=1;stats['downloaded']+=1
                    if row['license'].startswith('CC-BY-SA-'):stats['sharealike_pending_review']+=1
                    print(f"  {have}/{per_group}",flush=True)
                except HTTPError as e:
                    if e.code in (429,503):raise
                    failed+=1;stats['download_error']+=1
                except (OSError,ValueError,Image.DecompressionBombError):failed+=1;stats['download_error']+=1
        except HTTPError as e:
            if e.code in (429,503):
                print('Limitation du fournisseur : arret, fichiers deja acquis conserves. Relancer ulterieurement.',flush=True);limited=True
            else:failed+=1
        except (URLError,RuntimeError,ValueError) as e:
            failed+=1;print('Categorie non disponible : '+type(e).__name__,flush=True)
        diagnostics.append({'group':g['category'],'before':before,'after':have,'counters':dict(stats)})
        print('  Bilan : '+json.dumps(dict(stats),ensure_ascii=False),flush=True)
        if limited:break
    save(root/'references.json',catalog)
    save(root/'collection-report.json',{'photos':len(catalog['photos']),'groups':diagnostics,'limited':limited,'errors':failed,'split_counts':dict(Counter(r['split'] for r in catalog['photos'])),'license_counts':dict(Counter(r['license'] for r in catalog['photos']))})
    print('Repartition : '+json.dumps(dict(Counter(r['split'] for r in catalog['photos']))),flush=True)
    print(f"PHOTOS : {len(catalog['photos'])} | incidents de collecte : {failed}",flush=True)
    print('CHEMIN : '+str(root),flush=True)
    return catalog
def default_library():
    return Path.home()/'Downloads'/'ColorShift-References'

def find_library(selected):
    """Resolve selected root, manifest, or a child directory; never silently use an unrelated library."""
    p=Path(selected).expanduser().resolve()
    if p.is_file():
        if p.name!='references.json':return None
        p=p.parent
    if not p.is_dir():return None
    for candidate in (p,*p.parents):
        if (candidate/'references.json').is_file():return candidate
    child=p/'ColorShift-References'
    if (child/'references.json').is_file():return child
    return None

def verified_catalog_rows(root):
    data=load_catalog(root);rows=[];bad=Counter();ids=set();hashes=set();groups={}
    excluded=root/'excluded.txt'
    blocked={s.strip() for s in excluded.read_text(encoding='utf-8-sig').splitlines() if s.strip()} if excluded.exists() else set()
    for r in data['photos']:
        if not isinstance(r,dict) or not all(isinstance(r.get(k),str) and r[k].strip() for k in ('id','name','group','split','file','sha256','author','license_url','source_page')):
            bad['metadata_invalid']+=1;continue
        if r['id'] in blocked:bad['excluded']+=1;continue
        if r['split'] not in ('train','validation','test') or not license_id(r['license_url']) or license_id(r['license_url'])!=r.get('license') or r.get('camera')!='UNKNOWN' or r.get('identity_status')!='CATEGORY_LABEL_UNVERIFIED' or not trusted_url(r['source_page'],'commons.wikimedia.org'):
            bad['metadata_invalid']+=1;continue
        if r['id'] in ids or r['sha256'] in hashes:bad['duplicate']+=1;continue
        group=r['group'].casefold()
        if group in groups and groups[group]!=r['split']:raise ValueError('Reference group leakage')
        p=(root/r['file']).resolve()
        if not p.is_relative_to(root.resolve()) or not p.is_file():bad['missing_file']+=1;continue
        try:
            if sha(p)!=r['sha256']:bad['hash_mismatch']+=1;continue
            with Image.open(p) as im:im.verify()
        except (OSError,ValueError,Image.DecompressionBombError):bad['invalid_file']+=1;continue
        ids.add(r['id']);hashes.add(r['sha256']);groups[group]=r['split'];rows.append(r)
    return rows,bad

def select_folder():
    from tkinter import Tk,filedialog
    root=Tk();root.withdraw();root.attributes('-topmost',True)
    try:return filedialog.askdirectory(title='Choisir le dossier contenant references.json',initialdir=str(default_library() if default_library().is_dir() else Path.home()/'Downloads'))
    finally:root.destroy()
def register(root):
    root=find_library(root)
    if root is None:
        print('CATALOGUE INTROUVABLE : selectionner le dossier ColorShift-References contenant references.json, et non un dossier vide.',flush=True)
        print('Chemin habituel : '+str(default_library()),flush=True)
        print('Si le fichier manque, relancer TELECHARGER_REFERENCES.bat.',flush=True)
        return 2
    print('Catalogue detecte : '+str(root/'references.json'),flush=True)
    try:rows,bad=verified_catalog_rows(root)
    except (OSError,ValueError,TypeError) as e:
        print('CATALOGUE INVALIDE : '+type(e).__name__,flush=True);return 2
    counts=Counter(r['split'] for r in rows)
    print('Photos valides : '+str(len(rows))+' | '+json.dumps(dict(counts)),flush=True)
    print('Fichiers ignores : '+json.dumps(dict(bad)),flush=True)
    if not rows or not counts['train'] or not counts['validation']:
        print('CORPUS INCOMPLET : des photos d entrainement et de validation distinctes sont necessaires. Relancer TELECHARGER_REFERENCES.bat.',flush=True)
        return 2
    print('Les licences annoncees ne garantissent pas tous les droits ni la confidentialite. Verifier notamment personnes, plaques, identites et droits tiers. Les photos sont non calibrees ; elles servent seulement a une observation experimentale.')
    if input('Corpus verifie pour apprentissage et usage vise ? Taper OUI pour activer : ').strip()!='OUI':
        print('Non active. Les fichiers restent disponibles.');return 2
    sa=any(r['license'].startswith('CC-BY-SA-') for r in rows)
    allow_sa=False
    if sa:
        print('CC BY-SA : usage commercial permis sous conditions, attribution et partage a l identique des adaptations le cas echeant. Pas de garantie concernant les poids ou sorties. Sans validation specifique ces photos restent exclues.')
        allow_sa=input('Conditions CC BY-SA verifiees et acceptees pour cet apprentissage ? OUI/non : ').strip()=='OUI'
    selected=[r for r in rows if not r['license'].startswith('CC-BY-SA-') or allow_sa]
    counts=Counter(r['split'] for r in selected)
    print('Corpus autorise : '+json.dumps(dict(counts)),flush=True)
    if not counts['train'] or not counts['validation']:
        print('CORPUS AUTORISE INCOMPLET : activation non modifiee.',flush=True);return 2
    approved=[r['id']+':'+r['sha256'] for r in selected]
    save(CONFIG,{'schema':1,'root':str(root),'approved_for_observation':True,'allow_sharealike':allow_sa,'approved_files':approved})
    print('Dossier actif : '+str(root),flush=True);return 0
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['download','register']);p.add_argument('--root',type=Path);p.add_argument('--per-group',type=int,default=20);a=p.parse_args()
    if a.action=='download':
        root=a.root or default_library()
        collect(root,a.per_group)
        return 0
    if a.root:chosen=str(a.root)
    elif (default_library()/'references.json').is_file():
        print('Dossier telecharge detecte : '+str(default_library()),flush=True)
        chosen=str(default_library()) if input('Utiliser ce dossier ? [OUI/non] : ').strip().casefold() in ('','oui','o') else select_folder()
    else:chosen=select_folder()
    if not chosen:return 2
    return register(Path(chosen))
if __name__=='__main__':raise SystemExit(main())
