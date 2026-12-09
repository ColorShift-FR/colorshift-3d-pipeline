"""Autonomous low-rate random CarImages acquisition for weak, non-metric learning.
Only metadata/quality-passing public photographs, never a certified identity or camera.
A separate local cache preserves all previous user-approved data.
"""
import hashlib,json,random,re,sqlite3,shutil,time
from pathlib import Path
from collections import Counter,defaultdict
from urllib.error import HTTPError,URLError
import numpy as np
from PIL import Image,ImageOps
from cs_carimages import HOME,DB,DOI,initialize,cache_candidate,old_ids,MIN_FREE
from cs_reference_download import CONFIG,default_library,save,sha,license_id,trusted_url
from cs_web_quality import near_duplicate
from cs_web_photos import BAD_TITLE
ROOT=Path(__file__).resolve().parents[1]
AUTO=ROOT/'local'/'v4-auto'
CACHE=HOME/'learning-cache'
STATE=AUTO/'collection.json'
MAX_PHOTOS=6000
MAX_TRIES=24

def read_state(path=STATE):
    if not path.is_file():return {'schema':1,'round':0,'attempted':[],'records':[],'rejected':0,'retry_after':0}
    d=json.loads(path.read_text(encoding='utf-8-sig'))
    if d.get('schema')!=1:raise ValueError('Invalid random reference collection state')
    return d

def model_group(group):
    # Hold every generation of the same catalogue make/model in one split.
    return '/'.join(group.casefold().split('/')[:2])

def split_for(group):
    h=int(hashlib.sha256(model_group(group).encode('utf-8')).hexdigest()[:8],16)%10
    return 'validation' if h==8 else ('test' if h==9 else 'train')

def random_candidates(db,attempted,seed,limit=MAX_TRIES,per_group=1):
    """Uniform random catalogue model groups; select one file per group per pass."""
    if limit<=0:return []
    if not 1<=per_group<=5:raise ValueError('Reference group limit')
    with sqlite3.connect(db) as con:
        con.row_factory=sqlite3.Row
        rows=[dict(r) for r in con.execute('SELECT * FROM photos') if str(r['id']) not in attempted and not BAD_TITLE.search(r['filename'])]
    by=defaultdict(list)
    for r in rows:by[model_group(r['group_id'])].append(r)
    rng=random.Random(seed)
    pools={s:[] for s in ('train','validation','test')}
    for g,items in by.items():
        anchor=rng.choice(items)
        same=[r for r in items if r['group_id']==anchor['group_id'] and r['id']!=anchor['id']]
        rng.shuffle(same)
        pools[split_for(g)].append([anchor]+same[:per_group-1])
    for pool in pools.values():rng.shuffle(pool)
    result=[]
    # Ensure held-out examples are collected as well as training samples.
    order=('validation','train','test','train','train','train','train','train')
    while len(result)<limit and any(pools.values()):
        for split in order:
            if pools[split] and len(result)<limit:result.extend(pools[split].pop()[:limit-len(result)])
    return result

def blocked_ids():
    from cs_web_photos import records,decisions,valid_decision
    blocked=old_ids()
    roots=[default_library()]
    if CONFIG.is_file():
        cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
        if cfg.get('root'):roots.append(Path(cfg['root']))
    for root in set(roots):
        if not root.is_dir():continue
        for r in records(root):
            d=decisions(root,r)
            p=(root/r.get('file','')).resolve()
            if not p.is_relative_to(root.resolve()) or not p.is_file() or (valid_decision(r,d) and d['decision']=='REJECTED'):
                blocked.add(r['id'])
    return blocked

def cutout(path,box):
    """GrabCut from a detected car box. Conservative approximate mask, not a 3D annotation."""
    import cv2
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((640,640),Image.Resampling.LANCZOS)
        arr=np.array(im)
    h,w=arr.shape[:2]
    x0,y0,x1,y1=np.rint(np.array(box)*[w,h,w,h]).astype(int)
    x0=max(1,x0);y0=max(1,y0);x1=min(w-1,x1);y1=min(h-1,y1)
    if x1-x0<32 or y1-y0<24:raise ValueError('Weak crop')
    mask=np.zeros((h,w),np.uint8)
    bg=np.zeros((1,65),np.float64);fg=np.zeros((1,65),np.float64)
    cv2.setRNGSeed(731)
    cv2.grabCut(arr,mask,(int(x0),int(y0),int(x1-x0),int(y1-y0)),bg,fg,4,cv2.GC_INIT_WITH_RECT)
    binary=np.isin(mask,[cv2.GC_FGD,cv2.GC_PR_FGD]).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(binary,connectivity=8)
    if n<2:raise ValueError('Empty foreground')
    i=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    main=labels==i
    if main.sum()/max(1,binary.sum())<.90:raise ValueError('Fragmented foreground')
    x,y,bw,bh,area=[int(v) for v in stats[i]]
    cover=area/max(1,(x1-x0)*(y1-y0))
    if not .25<=cover<=.98 or bw<.68*(x1-x0) or bh<.65*(y1-y0):raise ValueError('Unreliable foreground mask')
    if min(x,y,w-x-bw,h-y-bh)<2:raise ValueError('Clipped foreground')
    rgba=np.concatenate([arr,(main*255).astype(np.uint8)[:,:,None]],axis=2)
    im=Image.fromarray(rgba,'RGBA').crop((x,y,x+bw,y+bh))
    im.thumbnail((96,96),Image.Resampling.LANCZOS)
    # Canonicalized only for single-view appearance comparison.
    # This is not a calibrated camera or metrically correct crop.
    out=Image.new('RGBA',(128,128))
    out.paste(im,((128-im.width)//2,(128-im.height)//2))
    return out,{'coverage':float(cover),'component_fraction':float(main.sum()/max(1,binary.sum()))}

class TrainingFilter:
    def __init__(self):
        from cs_cleanup_detector import VehicleDetector
        self.detector=VehicleDetector();self.results={}
    def inspect(self,paths):
        result=[]
        for path,r in zip(paths,self.detector.inspect_details(paths)):
            ok,reason,confidence=r['decision']
            if ok and r['person_detected']:ok=False;reason='person_detected'
            if ok and r['box'] is not None:
                try:self.results[str(path)]=cutout(path,r['box'])
                except (ValueError,RuntimeError) as e:ok=False;reason='uncertain_mask'
                except Exception as e:
                    # GrabCut can throw cv2.error on degenerate initializations.
                    import cv2
                    if not isinstance(e,cv2.error):raise
                    ok=False;reason='uncertain_mask'
            else:ok=False
            result.append((ok,reason,confidence))
        return result

def valid_records(state,cache=CACHE):
    result=[];hashes=set()
    blocked=blocked_ids()
    for r in state['records']:
        try:
            if r.get('id') in blocked:continue
            if r['split']!=split_for(r['group']) or not trusted_url(r['source_page'],'commons.wikimedia.org'):continue
            lic=license_id(r['license_url'])
            if not lic or lic.startswith('CC-BY-SA-') or lic!=r['license'] or not r.get('author'):continue
            if r.get('camera')!='UNKNOWN' or r.get('identity_status')!='CATALOG_LABEL_UNVERIFIED':continue
            p=(cache/r['file']).resolve();mask=(cache/r['weak_mask']).resolve()
            if not p.is_relative_to(cache.resolve()) or not mask.is_relative_to(cache.resolve()) or not p.is_file() or not mask.is_file():continue
            if sha(p)!=r['sha256'] or sha(mask)!=r['weak_mask_sha256'] or r['sha256'] in hashes:continue
            hashes.add(r['sha256']);result.append({**r,'path':str(p),'target':str(mask)})
        except (OSError,ValueError,KeyError,TypeError):continue
    return result

def collect_round(budget=8):
    initialize()
    AUTO.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    state=read_state()
    if time.time()<state.get('retry_after',0):return 'RATE_LIMITED',valid_records(state)
    if shutil.disk_usage(CACHE).free<MIN_FREE:return 'DISK_LOW',valid_records(state)
    if len(state['records'])>=MAX_PHOTOS:return 'CACHE_FULL',valid_records(state)
    attempted=set(state['attempted'])
    candidates=random_candidates(DB,attempted,731+int(state['round']),per_group=3)
    if not candidates:return 'EXHAUSTED',valid_records(state)
    detector=TrainingFilter()
    blocked=blocked_ids()
    hashes={r['sha256'] for r in state['records']}
    seen=[r.get('quality',{}).get('dhash') for r in state['records']]
    seen=[h for h in seen if isinstance(h,str)]
    saved=0;status='COLLECTING'
    state['round']+=1
    for row in candidates:
        if saved>=budget or len(state['records'])>=MAX_PHOTOS:break
        print('Recherche aleatoire : '+row['group_id'],flush=True)
        try:
            candidate=cache_candidate(row,row['group_id'],detector,blocked,seen,cache_root=CACHE)
            attempted.add(str(row['id']))
            if not candidate:
                state['rejected']+=1
            else:
                r=candidate['meta'];p=Path(candidate['path'])
                h=r['sha256']
                if h in hashes:
                    state['rejected']+=1
                else:
                    target,quality=detector.results.pop(str(p))
                    path=CACHE/(r['id']+'-weak.png')
                    temp=path.with_suffix('.tmp');target.save(temp,format='PNG');temp.replace(path)
                    record={**r,'weak_mask':path.name,'weak_mask_sha256':sha(path),'weak_mask_quality':quality,'split':split_for(r['group']),'identity_status':'CATALOG_LABEL_UNVERIFIED','camera':'UNKNOWN','training_annotation':'APPROXIMATE_GRABCUT_SINGLE_VIEW','rights_status':'LICENSE_METADATA_ONLY'}
                    state['records'].append(record);hashes.add(h);seen.append(r['quality']['dhash']);saved+=1
        except HTTPError as exc:
            if exc.code in (429,503):
                try:delay=max(1800,int(exc.headers.get('Retry-After','1800')))
                except (ValueError,TypeError):delay=1800
                state['retry_after']=time.time()+delay;status='RATE_LIMITED'
                break
            if exc.code==404:attempted.add(str(row['id']))
        except (URLError,TimeoutError,OSError) as exc:
            print('Collecte reportee : '+type(exc).__name__,flush=True)
            status='OFFLINE';break
        except (ValueError,RuntimeError) as exc:
            # API/schema/inference error must not be recorded as a permanent rejection.
            print('Collecte reportee : '+type(exc).__name__,flush=True)
            status='COLLECTION_ERROR';break
        finally:
            state['attempted']=sorted(attempted);save(STATE,state)
    state['attempted']=sorted(attempted);save(STATE,state)
    del detector
    import torch
    if torch.cuda.is_available():torch.cuda.empty_cache()
    rows=valid_records(state)
    print(f'CARIMAGES | +{saved} photos | {len(rows)} utilisables | {len(attempted)} candidates examinees',flush=True)
    return status,rows
