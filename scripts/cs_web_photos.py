"""Low-rate worldwide Commons collector, isolated review queue and approved-only ingestion.
No external detector or automatic semantic approval. No files are sent to GitHub.
"""
import argparse,hashlib,io,json,re,shutil,threading,time,random
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from PIL import Image,ImageOps
from cs_reference_download import CONFIG,ROOT,load_catalog,query,pages,metadata,slug,get,MAX_IMAGE,sha,license_id,trusted_url,save
from cs_web_quality import inspect_image,near_duplicate,FILTER_VERSION

PENDING_LIMIT=150
MAX_PER_MODEL=8
MIN_FREE=5*1024**3
ROOT_CATEGORY='Automobiles by brand'
SKIP=re.compile(r'\b(interiors?|details?|engines?|logos?|brochures?|diagrams?|concepts?|prototypes?|toys?|miniatures?|racing|rally|accidents?|wheels?|chassis|unidentified|by|in art|police|taxis?|museums?|shows?|events?|groups?|parking|traffic|collections?)\b',re.I)
BAD_TITLE=re.compile(r'\b(car show|motor show|auto show|car meet|parking lot|traffic jam|lineup|line-up|multiple cars|group of|dealership|collection|interior|dashboard|wreck|crash|render|screenshot|collage|advertisement)\b',re.I)

def load_json(path,default):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else default

def catalog_root():
    c=load_json(CONFIG,{})
    if c.get('schema')!=1 or c.get('approved_for_observation') is not True:return None
    r=Path(c['root']).resolve()
    return r if r.is_dir() else None

def queue(root):return root/'web-photos'
def records(root):
    for p in sorted((queue(root)/'items').glob('commons-*.json')):
        try:
            r=load_json(p,{})
            if re.fullmatch(r'commons-\d+',str(r.get('id',''))) and p.stem==r['id']:yield r
        except (OSError,ValueError,TypeError):continue

def decisions(root,r):
    try:return load_json(queue(root)/'review'/f"{r['id']}.json",{})
    except (OSError,ValueError):return {}

def valid_decision(r,d):
    return d.get('sha256')==r.get('sha256') and d.get('decision') in ('APPROVED','REJECTED')

def stats(root):
    counts=Counter()
    for r in records(root):
        d=decisions(root,r)
        counts[d['decision'].lower() if valid_decision(r,d) else 'pending']+=1
    s=load_json(queue(root)/'state.json',{})
    return {'web_pending':counts['pending'],'web_approved':counts['approved'],'web_rejected':counts['rejected']+int(s.get('technical_rejected',0)),'web_brands':len(s.get('brands',[]))}

def subcats(category,limit=1000):
    args=dict(list='categorymembers',cmtitle='Category:'+category,cmtype='subcat',cmnamespace=14,cmlimit=200)
    result=[]
    while len(result)<limit:
        d=query(args)
        result.extend(x['title'][9:] for x in d.get('query',{}).get('categorymembers',[]) if x.get('title','').startswith('Category:'))
        if not d.get('continue'):break
        args.update(d['continue'])
    return result[:limit]

def discover_brands():
    return sorted({c[:-len(' automobiles')] for c in subcats(ROOT_CATEGORY,2000) if c.endswith(' automobiles') and len(c)>len(' automobiles') and not SKIP.search(c)})

def model_categories(brand):
    found=[]
    for parent in (brand+' automobiles by model',brand+' automobiles'):
        for c in subcats(parent,500):
            if c.casefold().startswith(brand.casefold()+' ') and not SKIP.search(c) and not c.endswith(' automobiles'):
                found.append(c)
    return list(dict.fromkeys(found))

def norm(s):return ' '.join(re.findall(r'\w+',s.casefold()))

def heldout_brands(root):
    # Preserve the existing fixed holdouts, including aliases/generations within each brand.
    starter=load_json(ROOT/'references'/'commons-starter.json',[])
    blocked={norm(g['make']) for g in starter if g['split']!='train'}
    for r in load_catalog(root)['photos']:
        if r.get('split')!='train':
            name=norm(str(r.get('name','')))
            if name:blocked.add(name.split()[0])
    return blocked

def allowed_brand(brand,blocked):
    b=norm(brand)
    return not any(b==x or b.startswith(x+' ') or x.startswith(b+' ') for x in blocked)

def collect_round(root,budget=6):
    q=queue(root);q.mkdir(parents=True,exist_ok=True)
    state_path=q/'state.json'
    state=load_json(state_path,{'schema':1,'brand_index':0,'technical_rejected':0,'models':{},'cursor':{},'attempted':[]})
    if shutil.disk_usage(root).free<MIN_FREE:return 'DISK_LOW'
    existing=list(records(root))
    pending=sum(not valid_decision(r,decisions(root,r)) for r in existing)
    if pending>=PENDING_LIMIT:return 'QUEUE_FULL'
    if not state.get('brands'):
        state['brands']=discover_brands()
        # Avoid exhausting one alphabetical region of the global catalog first.
        random.Random(731).shuffle(state['brands'])
        save(state_path,state)
    brands=state['brands']
    if not brands:return 'NO_BRANDS'
    blocked=heldout_brands(root)
    original=load_catalog(root)['photos']
    known={r['id'] for r in original+existing};hashes={r['sha256'] for r in original+existing}
    attempted=set(state.get('attempted',[]))
    count=0;examined=0
    # Advance brand and model cursors persistently, even when a group has no suitable files.
    for _ in range(min(3,len(brands))):
        brand=brands[state['brand_index']%len(brands)];state['brand_index']+=1
        if not allowed_brand(brand,blocked):continue
        if brand not in state['models']:state['models'][brand]=model_categories(brand)
        models=state['models'][brand]
        if not models:continue
        cursor=state['cursor'].get(brand,0);category=models[cursor%len(models)];state['cursor'][brand]=cursor+1
        if sum(r['group']==category for r in existing)>=MAX_PER_MODEL:continue
        # Discover explicit generation/variant children as new model candidates, not as the parent label.
        if category not in state.setdefault('expanded',[]):
            children=[c for c in subcats(category,100) if norm(c).startswith(norm(category)+' ') and not SKIP.search(c)]
            models.extend(c for c in children if c not in models)
            state['expanded'].append(category)
        group={'make':brand,'model':category[len(brand):].strip(),'category':category,'split':'train'}
        # The exact model is a candidate label, confirmed by a local reviewer.
        for page_index,page in enumerate(pages(category)):
            if page_index>=125:break
            if count>=budget or examined>=40 or pending>=PENDING_LIMIT:break
            pid=page.get('pageid')
            id='commons-'+str(pid)
            if id in known or id in attempted:continue
            examined+=1
            r=metadata(page,group)
            if not r or BAD_TITLE.search(r['title']):
                attempted.add(id);state['technical_rejected']+=1;continue
            try:
                raw=get(r['download_url'],MAX_IMAGE,'upload.wikimedia.org')
                h=hashlib.sha256(raw).hexdigest()
                if h in hashes:
                    attempted.add(id);state['technical_rejected']+=1;continue
                with Image.open(io.BytesIO(raw)) as im:
                    ok,reason,metrics=inspect_image(im)
                    ext='.png' if im.format=='PNG' else '.jpg' if im.format=='JPEG' else None
                if not ok or not ext or any(x['group']==category and x.get('quality',{}).get('dhash') and near_duplicate(metrics['dhash'],x['quality']['dhash']) for x in existing):
                    attempted.add(id);state['technical_rejected']+=1;continue
                if shutil.disk_usage(root).free<MIN_FREE:break
                p=q/'photos'/slug(brand)/slug(group['model'])/(id+ext);p.parent.mkdir(parents=True,exist_ok=True)
                tmp=p.with_suffix('.part');tmp.write_bytes(raw);tmp.replace(p)
                r.update(make=brand,file=p.relative_to(root).as_posix(),sha256=h,quality=metrics,source_category=category,web_review_required=True,downloaded_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
                save(q/'items'/f'{id}.json',r)
                existing.append(r);known.add(id);hashes.add(h);attempted.add(id);count+=1;pending+=1
                if sum(x['group']==category for x in existing)>=MAX_PER_MODEL:break
            except HTTPError as e:
                if e.code in (429,503):
                    state['attempted']=sorted(attempted);save(state_path,state);return 'RATE_LIMITED'
                # Network errors are not quality rejections.
            except (OSError,ValueError,Image.DecompressionBombError):continue
        state['attempted']=sorted(attempted);save(state_path,state)
        if count>=budget or examined>=40:break
    state['attempted']=sorted(attempted);save(state_path,state)
    print(f'WEB PHOTO : {count} nouvelles candidates; {stats(root)}',flush=True)
    return 'COLLECTING'

def loop(stop):
    while not stop.is_set():
        wait=120
        try:root=catalog_root()
        except (OSError,ValueError,TypeError,KeyError):root=None
        if root:
            try:
                status=collect_round(root)
                save(queue(root)/'status.json',{'status':status})
                if status=='RATE_LIMITED':wait=1800
                elif status in ('QUEUE_FULL','DISK_LOW'):wait=600
            except HTTPError as e:
                wait=1800 if e.code in (429,503) else 600
                print('WEB PHOTO : collecte reportee (HTTP '+str(e.code)+')',flush=True)
            except Exception as e:
                print('WEB PHOTO : collecte reportee ('+type(e).__name__+')',flush=True)
                wait=600
        stop.wait(wait)

def start():
    stop=threading.Event()
    threading.Thread(target=loop,args=(stop,),daemon=True,name='colorshift-web-photos').start()
    return stop

def approved_rows(root,existing_rows):
    """Only explicit image-specific, hash-bound approvals; never alter original catalog."""
    result=[];ids={r['id'] for r in existing_rows};hashes={r['sha256'] for r in existing_rows}
    blocked=heldout_brands(root)
    excluded=root/'excluded.txt'
    exclusions=set(excluded.read_text(encoding='utf-8-sig').splitlines()) if excluded.exists() else set()
    for r in records(root):
        try:
            d=decisions(root,r)
            if not valid_decision(r,d) or d['decision']!='APPROVED' or d.get('single_vehicle_reviewed') is not True:continue
            if r['id'] in ids or r['id'] in exclusions or r['sha256'] in hashes or r['split']!='train':continue
            if not allowed_brand(r['make'],blocked):continue
            if r.get('quality',{}).get('filter_version')!=FILTER_VERSION or not license_id(r['license_url']) or license_id(r['license_url'])!=r.get('license') or not trusted_url(r['source_page'],'commons.wikimedia.org'):continue
            p=(root/r['file']).resolve()
            if not p.is_relative_to(queue(root).resolve()) or not p.is_file() or sha(p)!=r['sha256']:continue
            if r.get('camera')!='UNKNOWN' or r.get('identity_status')!='CATEGORY_LABEL_UNVERIFIED':continue
            ids.add(r['id']);hashes.add(r['sha256']);result.append(r)
        except (KeyError,OSError,ValueError,TypeError):continue
    return result

def review(root):
    import tkinter as tk
    from tkinter import messagebox
    from PIL import ImageTk
    app=tk.Tk();app.title('ColorShift - verification des nouvelles photos')
    label=tk.Label(app,wraplength=950,justify='left');label.pack(padx=10,pady=8)
    picture=tk.Label(app);picture.pack()
    buttons=tk.Frame(app);buttons.pack(pady=12)
    items=[r for r in records(root) if not valid_decision(r,decisions(root,r))]
    current=[None]
    def advance():
        while items:
            r=items.pop(0)
            try:
                p=(root/r['file']).resolve()
                if not p.is_relative_to(queue(root).resolve()) or sha(p)!=r['sha256']:continue
                with Image.open(p) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((900,520))
                pic=ImageTk.PhotoImage(im);picture.configure(image=pic);picture.image=pic
                label.configure(text=f"{r['name']} | {r['license']} | {r['author']}\n{r['source_page']}\nVerifier : un seul vehicule dominant, entier, net, identite correcte, droits et vie privee. Batiment autorise.\n{len(items)+1} candidates restantes dans cette session.")
                current[0]=r;return
            except (OSError,ValueError,KeyError):continue
        current[0]=None;label.configure(text='Aucune autre candidate en attente.');picture.configure(image='');picture.image=None
    def decide(approved):
        r=current[0]
        if not r:return
        if approved and not messagebox.askyesno('Validation','Confirmer le vehicule unique et complet, le modele exact, les droits (y compris les conditions de licence) et la confidentialite ?'):return
        save(queue(root)/'review'/f"{r['id']}.json",{'sha256':r['sha256'],'decision':'APPROVED' if approved else 'REJECTED','single_vehicle_reviewed':approved})
        advance()
    tk.Button(buttons,text='Accepter pour apprentissage',command=lambda:decide(True),width=30).pack(side='left',padx=5)
    tk.Button(buttons,text='Rejeter',command=lambda:decide(False),width=14).pack(side='left',padx=5)
    tk.Button(buttons,text='Passer',command=advance,width=12).pack(side='left',padx=5)
    advance();app.mainloop()
def main():
    root=catalog_root()
    if root is None:
        print('Activer d abord le dossier de references avec ACTIVER_REFERENCES.bat.');return 2
    review(root);return 0
if __name__=='__main__':raise SystemExit(main())
