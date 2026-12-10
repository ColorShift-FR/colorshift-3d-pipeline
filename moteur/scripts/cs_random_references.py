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
from cs_carimages import HOME,DB,DOI,initialize,cache_candidate,carapi_photo,provider_error_detail,old_ids,MIN_FREE
from cs_reference_download import CONFIG,default_library,save,sha,license_id,trusted_url
from cs_web_quality import near_duplicate
from cs_web_photos import BAD_TITLE
from cs_common_vehicles import is_common
from cs_reference_identity import coherent_groups,author_key
ROOT=Path(__file__).resolve().parents[1]
AUTO=ROOT/'local'/'v4-auto'
CACHE=HOME/'learning-cache'
STATE=AUTO/'collection.json'
MAX_PHOTOS=6000
MAX_TRIES=24
MAX_CARAPI_TRIES=8
CARAPI_BACKOFF_MIN=900
CARAPI_BACKOFF_MAX=3600
TRAINING_FILTER_VERSION=7
MASK_METHOD='MASKRCNN_COCO_HR_V1'
# Reject clearly unsuitable subjects, not the mere mention of a show or parking.
TRAINING_BAD_TITLE=re.compile(r'\b(interior|dashboard|wreck|crash|render|screenshot|collage|advertisement|scale model|toy car|engine bay|chassis|châssis|fahrgestell|rolling chassis|body off|body removed|without body|ohne karosserie|sans carrosserie|dismantled|disassembled|zerlegt|démonté|demontage|restoration project|barn find|cutaway|car wreck)\b',re.I)

def unsuitable_title(value):
    return bool(TRAINING_BAD_TITLE.search(str(value).replace('_',' ').replace('-',' ')))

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

def random_candidates(db,attempted,seed,limit=MAX_TRIES,per_group=1,priority=None,known_groups=(),complete_groups=(),preferred_authors=None):
    """Prefer everyday models, preserving deterministic model-level splits and diversity."""
    if limit<=0:return []
    if not 1<=per_group<=5:raise ValueError('Reference group limit')
    with sqlite3.connect(db) as con:
        con.row_factory=sqlite3.Row
        rows=[dict(r) for r in con.execute('SELECT * FROM photos') if str(r['id']) not in attempted and not unsuitable_title(r['filename'])]
    preferred_authors=preferred_authors or {}
    def same_author(r):return author_key(r) in preferred_authors.get(r['group_id'],set())
    by=defaultdict(list)
    for r in rows:by[model_group(r['group_id'])].append(r)
    rng=random.Random(seed)
    pools={s:[] for s in ('train','validation','test')}
    for g,items in by.items():
        hi=[r for r in items if max(r.get('width',0),r.get('height',0))>=2400]
        anchor=rng.choice(hi if hi and rng.random()<.85 else items)
        same=[r for r in items if r['group_id']==anchor['group_id'] and r['id']!=anchor['id']]
        rng.shuffle(same)
        same.sort(key=lambda r:(bool(author_key(anchor) and author_key(r)==author_key(anchor)),max(r.get('width',0),r.get('height',0))>=2400),reverse=True)
        pools[split_for(g)].append([anchor]+same[:per_group-1])
    for pool in pools.values():rng.shuffle(pool)
    if priority in pools:
        complete=set(complete_groups);known=set(known_groups)
        completion=[r for r in rows if r['group_id'] in complete and split_for(r['group_id'])==priority]
        rng.shuffle(completion)
        completion.sort(key=lambda r:(same_author(r),max(r.get('width',0),r.get('height',0))>=2400),reverse=True)
        fresh=[r for group in pools[priority] if model_group(group[0]['group_id']) not in known for r in group[:1]]
        # Complete ordinary vehicle groups first, then discover new ones.
        for pool in ([r for r in completion if is_common(r['group_id'])],
                     [r for r in fresh if is_common(r['group_id'])],
                     completion,fresh):
            if pool:return pool[:limit]
    result=[];draws=0
    # Prefer common models for four of every five group draws, when available.
    # Retain train/validation/test ordering and keep multiple views together.
    order=('validation','train','test','train','train','train','train','train')
    while len(result)<limit and any(pools.values()):
        for split in order:
            pool=pools[split]
            if not pool or len(result)>=limit:continue
            want_common=draws%5!=4
            i=next((i for i in range(len(pool)-1,-1,-1)
                    if is_common(pool[i][0]['group_id'])==want_common),len(pool)-1)
            result.extend(pool.pop(i)[:limit-len(result)])
            draws+=1
    return result

def prioritize_carapi(candidates,attempted,limit=MAX_CARAPI_TRIES):
    """One bounded lookup per model, before direct catalogue photo attempts."""
    preferred=[];seen=set()
    for row in candidates:
        group=model_group(row['group_id'])
        if group in seen:continue
        seen.add(group)
        ident='wikidata:'+group
        if ident not in attempted:
            preferred.append(dict(id=ident,group_id=group,provider='Wikidata/direct'))
        if len(preferred)>=limit:break
    return preferred+list(candidates)

def carapi_available(state,now=None):
    return (time.time() if now is None else now)>=state.get('carapi_retry_after',0)

def pause_carapi(state,now=None):
    failures=min(3,int(state.get('carapi_failures',0))+1)
    delay=min(CARAPI_BACKOFF_MAX,CARAPI_BACKOFF_MIN*2**(failures-1))
    state['carapi_failures']=failures
    state['carapi_retry_after']=(time.time() if now is None else now)+delay
    return delay

def resume_carapi(state):
    state['carapi_failures']=0
    state['carapi_retry_after']=0

def resolve_carapi(row,db=DB):
    make,model=row['group_id'].split('/',1)
    photo=carapi_photo(make.replace('-',' '),model.replace('-',' '))
    if not photo:return None
    # Match the exact Commons filename against the existing index to recover
    # a generation label. Never assign a generic P18 photo to an arbitrary generation.
    def normalize(name):
        return name.removeprefix('File:').replace('_',' ').strip().casefold()
    with sqlite3.connect(db) as con:
        con.row_factory=sqlite3.Row
        indexed=con.execute('SELECT group_id,filename FROM photos WHERE group_id=? OR group_id LIKE ?',
                            (row['group_id'],row['group_id']+'/%'))
        groups={r['group_id'] for r in indexed if normalize(r['filename'])==normalize(photo['filename'])}
    group=next(iter(groups)) if len(groups)==1 else row['group_id']
    return {**photo,'id':row['id'],'group_id':group}

def blocked_ids():
    from cs_web_photos import records,decisions,valid_decision
    blocked=set(old_ids())
    exclusions=AUTO/'excluded-references.txt'
    if exclusions.is_file():blocked.update(x.strip() for x in exclusions.read_text(encoding='utf-8-sig').splitlines() if x.strip() and not x.startswith('#'))
    # Mobile writes separate atomic decisions; never overwrite collection.json.
    # Explicit rejection blocks the Commons ID until the user reverses it.
    for review in (ROOT/'local'/'mobile'/'reviews').glob('commons-*.json'):
        ident=review.stem
        if not re.fullmatch(r'commons-[1-9][0-9]{0,20}',ident):continue
        try:
            d=json.loads(review.read_text(encoding='utf-8'))
            if d.get('id')==ident and d.get('decision')=='rejected':blocked.add(ident)
        except (OSError,ValueError,AttributeError):continue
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
    if x1-x0<24 or y1-y0<16:raise ValueError('Weak crop')
    mask=np.zeros((h,w),np.uint8)
    bg=np.zeros((1,65),np.float64);fg=np.zeros((1,65),np.float64)
    cv2.setRNGSeed(731)
    # A small margin permits the full silhouette even when detector boxes are tight.
    dx=max(2,int((x1-x0)*.05));dy=max(2,int((y1-y0)*.06))
    x0=max(1,x0-dx);y0=max(1,y0-dy);x1=min(w-1,x1+dx);y1=min(h-1,y1+dy)
    cv2.grabCut(arr,mask,(int(x0),int(y0),int(x1-x0),int(y1-y0)),bg,fg,4,cv2.GC_INIT_WITH_RECT)
    binary=np.isin(mask,[cv2.GC_FGD,cv2.GC_PR_FGD]).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(binary,connectivity=8)
    if n<2:raise ValueError('Empty foreground')
    i=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    main=labels==i
    fraction=float(main.sum()/max(1,binary.sum()))
    if fraction<.65:raise ValueError('Fragmented foreground')
    x,y,bw,bh,area=[int(v) for v in stats[i]]
    cover=area/max(1,(x1-x0)*(y1-y0))
    if not .12<=cover<=.995 or bw<.48*(x1-x0) or bh<.40*(y1-y0):raise ValueError('Unreliable foreground mask')
    if min(x,y,w-x-bw,h-y-bh)<1:raise ValueError('Clipped foreground')
    rgba=np.concatenate([arr,(main*255).astype(np.uint8)[:,:,None]],axis=2)
    im=Image.fromarray(rgba,'RGBA').crop((x,y,x+bw,y+bh))
    im.thumbnail((192,192),Image.Resampling.LANCZOS)
    # Canonicalized only for single-view appearance comparison.
    # This is not a calibrated camera or metrically correct crop.
    out=Image.new('RGBA',(256,256))
    out.paste(im,((256-im.width)//2,(256-im.height)//2))
    return out,{'coverage':float(cover),'component_fraction':float(main.sum()/max(1,binary.sum()))}

class TrainingFilter:
    def __init__(self,device=None):
        from cs_cleanup_detector import VehicleDetector
        self.device=device
        self.detector=VehicleDetector(device=device);self.results={};self.segmenter=None
    def inspect(self,paths):
        result=[]
        for path,r in zip(paths,self.detector.inspect_details(paths,training=True)):
            ok,reason,confidence=r['decision']
            if ok and r.get('person_near_vehicle',r['person_detected']):ok=False;reason='person_near_vehicle'
            if ok and r['box'] is not None:
                # Model initialization errors must not mark photos as bad.
                if self.segmenter is None:
                    from cs_vehicle_mask import VehicleMask
                    self.segmenter=VehicleMask(device=self.device)
                try:
                    image,quality=self.segmenter.cutout(path,r['box'])
                    quality['background_person_detected']=bool(r['person_detected'])
                    self.results[str(path)]=(image,quality)
                except (ValueError,RuntimeError) as e:ok=False;reason='uncertain_mask'
                except Exception as e:
                    # GrabCut can throw cv2.error on degenerate initializations.
                    import cv2
                    if not isinstance(e,cv2.error):raise
                    ok=False;reason='uncertain_mask'
            else:ok=False
            result.append((ok,reason,confidence))
        return result

def valid_records(state,cache=CACHE,allow_legacy=False):
    result=[];hashes=set()
    blocked=blocked_ids()
    for r in state['records']:
        try:
            if r.get('id') in blocked or unsuitable_title(r.get('title','')):continue
            if not allow_legacy and (r.get('weak_mask_quality',{}).get('mask_method')!=MASK_METHOD or r.get('mask_review')=='REJECTED'):continue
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

def migrate_filter(state):
    if state.get('training_filter_version')==TRAINING_FILTER_VERSION:return False
    # Reconsider automatic rejects once. Preserve all accepted records, and
    # recheck user exclusions before any download. Never erase source data.
    previous=set(state.get('attempted',[]))
    retained={str(r.get('catalog_photo_id')) for r in state['records'] if r.get('catalog_photo_id')}
    state['previous_filter_attempts']=len(previous)
    state['attempted']=sorted(retained)
    state['training_filter_version']=TRAINING_FILTER_VERSION
    return True

def review_legacy_masks(state,detector,cache=CACHE,limit=12,should_stop=None):
    # Re-segment a bounded number of existing references locally. Preserve originals
    # and old masks; pending/failed masks are excluded from all training.
    candidates=[r for r in valid_records(state,cache,allow_legacy=True)
                if r.get('weak_mask_quality',{}).get('mask_method')!=MASK_METHOD
                and r.get('mask_review_version')!=TRAINING_FILTER_VERSION][:limit]
    by_id={r['id']:r for r in state['records']}
    for row in candidates:
        if should_stop and should_stop():break
        source=Path(row['path']);record=by_id[row['id']]
        ok,reason,_=detector.inspect([source])[0]
        if ok:
            target,quality=detector.results.pop(str(source))
            path=cache/(record['id']+'-instance-v7.png')
            temp=path.with_suffix('.tmp');target.save(temp,format='PNG');temp.replace(path)
            record.update(weak_mask=path.name,weak_mask_sha256=sha(path),weak_mask_quality=quality,
                          training_annotation='APPROXIMATE_INSTANCE_SINGLE_VIEW',
                          use_masked_reference=bool(quality.get('background_person_detected')),mask_review='ACCEPTED')
        else:
            record.update(mask_review='REJECTED',mask_review_reason=reason)
        record['mask_review_version']=TRAINING_FILTER_VERSION
        save(STATE,state)
        print('  Ancienne reference : '+('masque ameliore' if ok else 'exclue : '+reason),flush=True)

def collect_round(budget=8,max_seconds=None,progress=None,detector_factory=None,should_stop=None):
    started=time.monotonic()
    def notify(done=0,total=0,accepted=0):
        if progress is not None:progress(done,total,accepted)
    notify()
    initialize()
    AUTO.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    state=read_state()
    if state.get('preferred_provider')!='WIKIDATA_DIRECT_V1':
        # The previous host's DNS failure must not delay the new direct route.
        resume_carapi(state)
        state['preferred_provider']='WIKIDATA_DIRECT_V1'
        save(STATE,state)
        print('Source prioritaire : Wikidata direct (sans serveur CarAPI).',flush=True)
    if migrate_filter(state):
        save(STATE,state)
        print('Filtre apprentissage V7 : segmentation automobile ; anciennes references a revalider ; exclusions utilisateur conservees.',flush=True)
    if shutil.disk_usage(CACHE).free<MIN_FREE:return 'DISK_LOW',valid_records(state)
    factory=detector_factory or TrainingFilter
    detector=None
    if should_stop and should_stop():return 'LOCAL_REHEARSAL',valid_records(state)
    if any(r.get('weak_mask_quality',{}).get('mask_method')!=MASK_METHOD and r.get('mask_review_version')!=TRAINING_FILTER_VERSION for r in state['records']):
        detector=factory()
        review_legacy_masks(state,detector,should_stop=should_stop)
    if time.time()<state.get('retry_after',0):return 'RATE_LIMITED',valid_records(state)
    if shutil.disk_usage(CACHE).free<MIN_FREE:return 'DISK_LOW',valid_records(state)
    if len(state['records'])>=MAX_PHOTOS:return 'CACHE_FULL',valid_records(state)
    attempted=set(state['attempted'])
    usable=valid_records(state)
    known={s:{model_group(r['group']) for r in usable if r['split']==s} for s in ('train','validation','test')}
    val_counts=Counter(r['group'] for r in usable if r['split']=='validation')
    val_rows=[r for r in usable if r['split']=='validation']
    coherent=coherent_groups(val_rows)
    val_pairs={model_group(g) for g in coherent}
    complete=[g for g in val_counts if model_group(g) not in val_pairs]
    hr_val={model_group(g) for g in coherent_groups(val_rows,2048)}
    authors=defaultdict(set)
    for r in usable:
        if author_key(r):authors[r['group']].add(author_key(r))
    if len(val_pairs)>=2 and len(hr_val)<2 and state['round']%2==0:
        complete=[g for g,n in val_counts.items() if model_group(g) not in hr_val]
        priority='validation'
    else:
        priority='validation' if len(val_pairs)<2 else ('train' if len(known['train'])<2 else None)
    # Keep common models represented in the independent validation set.
    common_val={model_group(g) for g in coherent if is_common(g)}
    if priority is None and len(common_val)<2 and state['round']%2==0:
        priority='validation'
        complete=[g for g in val_counts if g not in coherent and is_common(g)]
    if priority:print(f'Collecte prioritaire : {priority} ({len(known[priority])}/2 groupes distincts)',flush=True)
    candidates=random_candidates(DB,attempted,731+int(state['round']),per_group=3,priority=priority,known_groups=val_pairs if priority=='validation' else known.get(priority,()),complete_groups=complete if priority=='validation' else (),preferred_authors=authors)
    if not candidates:return 'EXHAUSTED',valid_records(state)
    print(f'Modeles courants prioritaires : {sum(is_common(r["group_id"]) for r in candidates)}/{len(candidates)} candidates.',flush=True)
    if carapi_available(state):candidates=prioritize_carapi(candidates,attempted)
    else:print(f'Wikidata en pause reseau ({max(1,int((state["carapi_retry_after"]-time.time())/60)+1)} min restantes) ; CarImages actif.',flush=True)
    if detector is None:detector=factory()
    blocked=blocked_ids()
    hashes={r['sha256'] for r in state['records']}
    seen=[r.get('quality',{}).get('dhash') for r in state['records']]
    seen=[h for h in seen if isinstance(h,str)]
    saved=0;status='COLLECTING';stats=Counter()
    state['round']+=1
    processed=0
    for index,row in enumerate(candidates):
        if should_stop and should_stop():break
        notify(processed,len(candidates),saved)
        if max_seconds is not None and index>0 and time.monotonic()-started>=max_seconds:
            status='TIME_BUDGET'
            print('Budget temps collecte atteint : entrainement avec le corpus local.',flush=True)
            break
        attempt_id=str(row['id'])
        is_carapi=row.get('provider')=='Wikidata/direct'
        if saved>=budget or len(state['records'])>=MAX_PHOTOS:break
        processed=index+1
        if is_carapi and not carapi_available(state):continue
        print(('Wikidata direct prioritaire : ' if is_carapi else 'CarImages secours : ')+row['group_id'],flush=True)
        try:
            before=stats.copy()
            if is_carapi:
                try:resolved=resolve_carapi(row)
                except HTTPError as exc:
                    if exc.code in (429,503):raise
                    stats['carapi_http_'+str(exc.code)]+=1
                    if exc.code>=500 or exc.code in (401,403,407,408):
                        delay=pause_carapi(state)
                        print('  Wikidata indisponible : '+provider_error_detail(exc)+f' ; pause {delay//60} min ; passage a CarImages.',flush=True)
                    else:print('  Wikidata : '+provider_error_detail(exc),flush=True)
                    continue
                except (OSError,ValueError,RuntimeError) as exc:
                    stats['carapi_unavailable']+=1
                    delay=pause_carapi(state)
                    print('  Wikidata indisponible : '+provider_error_detail(exc)+f' ; pause {delay//60} min ; passage a CarImages.',flush=True)
                    continue
                resume_carapi(state)
                if not resolved:
                    attempted.add(attempt_id);stats['carapi_no_photo']+=1;continue
                row=resolved
            if should_stop and should_stop():break
            if unsuitable_title(row['filename']):
                attempted.add(attempt_id);stats['incomplete_or_detail_title']+=1;continue
            candidate=cache_candidate(row,row['group_id'],detector,blocked,seen,cache_root=CACHE,training=True,stats=stats)
            attempted.add(attempt_id)
            if not candidate:
                state['rejected']+=1
                reasons=list((stats-before).elements())
                print('  Rejet : '+(', '.join(reasons) or 'unknown_filter'),flush=True)
            else:
                r=candidate['meta'];p=Path(candidate['path'])
                h=r['sha256']
                if h in hashes:
                    state['rejected']+=1;stats['duplicate_hash']+=1
                else:
                    target,quality=detector.results.pop(str(p))
                    path=CACHE/(r['id']+'-weak.png')
                    temp=path.with_suffix('.tmp');target.save(temp,format='PNG');temp.replace(path)
                    record={**r,'weak_mask':path.name,'weak_mask_sha256':sha(path),'weak_mask_quality':quality,'use_masked_reference':bool(quality.get('background_person_detected')),'split':split_for(r['group']),'identity_status':'CATALOG_LABEL_UNVERIFIED','camera':'UNKNOWN','training_annotation':'APPROXIMATE_INSTANCE_SINGLE_VIEW','rights_status':'LICENSE_METADATA_ONLY'}
                    state['records'].append(record);hashes.add(h);seen.append(r['quality']['dhash']);saved+=1
                    stats['accepted_carapi' if is_carapi else 'accepted_carimages']+=1
                    print('  Photo retenue : '+r['provider']+' | '+str(quality.get('target_resolution',256))+' px',flush=True)
        except HTTPError as exc:
            if exc.code in (429,503):
                try:delay=max(1800,int(exc.headers.get('Retry-After','1800')))
                except (ValueError,TypeError):delay=1800
                state['retry_after']=time.time()+delay;status='RATE_LIMITED'
                break
            stats['http_'+str(exc.code)]+=1
            print('  HTTP '+str(exc.code),flush=True)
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
    notify(processed,len(candidates),saved)
    del detector
    import torch
    if detector_factory is None and torch.cuda.is_available():torch.cuda.empty_cache()
    rows=valid_records(state)
    save(AUTO/'collection-diagnostic.json',{'filter_version':TRAINING_FILTER_VERSION,'round':state['round'],'accepted':saved,'status':status,'carapi_retry_after':state.get('carapi_retry_after',0),'carapi_failures':state.get('carapi_failures',0),'reasons':dict(stats)})
    print('Motifs de rejet : '+json.dumps(dict(stats),ensure_ascii=False),flush=True)
    print(f'WIKIDATA / CARIMAGES | +{saved} photos (Wikidata {stats["accepted_carapi"]}, CarImages {stats["accepted_carimages"]}) | {len(rows)} utilisables | {len(attempted)} candidates examinees',flush=True)
    return status,rows
