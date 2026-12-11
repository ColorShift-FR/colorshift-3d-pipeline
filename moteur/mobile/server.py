"""Private local mobile workshop. Expose only via a private HTTPS Tailscale Serve.
Only fixed lifecycle commands, no arbitrary shell, uploads or public binding.
"""
import argparse, base64, hashlib, hmac, io, json, os, re, secrets, sys, threading, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http.cookies import SimpleCookie, CookieError
from html.parser import HTMLParser
from urllib.parse import urlsplit, parse_qs
from PIL import Image, ImageOps, ImageDraw
try:
    from .programs import Programs,ProgramError
except ImportError:
    from programs import Programs,ProgramError

ENGINE=Path(__file__).resolve().parents[1]
LOCAL=ENGINE.parent/'local'
ASSETS=Path(__file__).resolve().parent
sys.path.insert(0,str(ENGINE/'scripts'))
from cs_angle_labels import options as angle_options,read_label,valid_index
from cs_reference_pilot import read_pilot, LIMIT as PILOT_LIMIT
from cs_cfv_auto import effective as cfv_effective,read_json as cfv_json
ID=re.compile(r'commons-[1-9][0-9]{0,20}\Z')
HEX=re.compile(r'[a-f0-9]{64}\Z')
REASONS={'incomplete','wrong_model','bad_mask','blurry','multiple_vehicles','other'}
VIEW_REASONS={'blurry','same_angle','wrong_angle','wrong_model','missing_details','bad_mask','other'}

def read_json(path,default):
    try:return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return default

def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+secrets.token_hex(8)+'.tmp')
    try:
        tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)

class ReloadSession:
    """Derive a cookie from the supervisor's random secret and a local nonce.

    The nonce is not a credential. Reloads keep the same secret; a fresh
    launcher generates a new one. Logout rotates the nonce persistently.
    """
    def __init__(self,password,path):
        self.password=password.encode('utf-8')
        self.path=path
        self.lock=threading.Lock()
        data=read_json(path,{})
        nonce=data.get('nonce') if isinstance(data,dict) else None
        if not isinstance(nonce,str) or not HEX.fullmatch(nonce):
            nonce=secrets.token_hex(32)
            atomic_json(path,{'nonce':nonce})
        self.token=self.derive(nonce)
    def derive(self,nonce):
        return hmac.new(self.password,('ColorShift-Mobile/session/v1:'+nonce).encode('ascii'),hashlib.sha256).hexdigest()
    def rotate(self):
        with self.lock:
            nonce=secrets.token_hex(32)
            atomic_json(self.path,{'nonce':nonce})
            self.token=self.derive(nonce)
            return self.token

def safe_file(root,name):
    if not isinstance(name,str) or not name or Path(name).name!=name:return None
    p=(root/name).resolve()
    return p if p.is_relative_to(root.resolve()) and p.is_file() else None

def digest(data):return hashlib.sha256(data).hexdigest()

class GalleryParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.fig=False;self.caption=False;self.src='';self.label='';self.views=[]
    def handle_starttag(self,tag,attrs):
        if tag=='figure':self.fig=True;self.src='';self.label=''
        if self.fig and tag=='img':self.src=dict(attrs).get('src','')
        if self.fig and tag=='figcaption':self.caption=True
    def handle_data(self,data):
        if self.caption:self.label+=data
    def handle_endtag(self,tag):
        if tag=='figcaption':self.caption=False
        if tag=='figure':
            m=re.match(r'^(0[1-9]|1[0-9]|20)\s*·\s*az ',self.label)
            if self.fig and m and self.src.startswith('data:image/png;base64,'):
                self.views.append(dict(view=int(m[1]),label=self.label,image=self.src))
            self.fig=False;self.caption=False

def app_icon():
    im=Image.new('RGB',(180,180),'#111827')
    d=ImageDraw.Draw(im);d.arc((35,35,145,145),45,315,fill='#77a6ff',width=18)
    d.polygon([(100,52),(149,52),(136,75),(92,75),(82,89),(122,89),(107,113),(58,113),(74,89)],fill='white')
    out=io.BytesIO();im.save(out,format='PNG');return out.getvalue()

class Store:
    def __init__(self,local=LOCAL):
        self.local=local
        self.cache=local/'carimages'/'learning-cache'
        self.preview=local/'apprentissage'
        self.reviews=local/'mobile'/'reviews'
        self.feedback=local/'mobile'/'feedback'
        self.angle_labels=local/'mobile'/'angle-labels'
    def records(self):
        state=read_json(self.local/'v4-auto'/'collection.json',{})
        return {r['id']:r for r in state.get('records',[]) if isinstance(r,dict)
                and isinstance(r.get('id'),str) and ID.fullmatch(r['id'])}
    def decision(self,ident):
        if not ID.fullmatch(ident):return {}
        return read_json(self.reviews/(ident+'.json'),{})
    def reference_pilot(self):
        d=read_pilot(self.local/'mobile'/'reference-pilot.json')
        rows=self.records();items=[];waiting=[]
        done={x.get('id') for x in d.get('items',[]) if isinstance(x,dict)}
        for item in d.get('items',[])[:PILOT_LIMIT]:
            if not isinstance(item,dict):continue
            row=rows.get(item.get('id'))
            if not row or row.get('sha256')!=item.get('sha256') or row.get('weak_mask_sha256')!=item.get('mask_sha256'):continue
            if self.decision(row['id']).get('decision')=='rejected':continue
            items.append({**{k:item.get(k) for k in ('id','decision','reason','angle','candidate_angle','mirror_agrees','angle_margin','quality_margin','orientation_score')},'group':row.get('group',''),'title':row.get('title',''),'manual_angle':read_label(self.angle_labels,row),'manual_decision':self.decision(row['id']).get('decision','pending')})
        for sel in d.get('selection',[])[:PILOT_LIMIT]:
            if not isinstance(sel,dict) or sel.get('id') in done:continue
            row=rows.get(sel.get('id'))
            if not row or row.get('sha256')!=sel.get('sha256') or row.get('weak_mask_sha256')!=sel.get('mask_sha256'):continue
            manual=self.decision(row['id']).get('decision','pending')
            if manual=='rejected':continue
            waiting.append(dict(id=row['id'],group=row.get('group',''),title=row.get('title',''),decision='waiting',reason='not_analysed',angle=None,manual_angle=read_label(self.angle_labels,row),manual_decision=manual))
        return {'waiting':waiting,'phase':d.get('phase','NOT_STARTED'),'error':d.get('error'),'failed_phase':d.get('failed_phase'),'files_done':d.get('files_done',0),'files_total':d.get('files_total',0),'cfv_metrics':d.get('cfv_metrics',{}),'current_file':d.get('current_file',''),'updated':d.get('updated'),'total':min(PILOT_LIMIT,len(d.get('selection',[]))),'items':items,'angle_options':angle_options()}
    def reference_list(self,offset=0,limit=20,mode='pending'):
        rows=[]
        for ident,r in reversed(list(self.records().items())):
            review=self.decision(ident)
            info=cfv_effective(r,self.local/'mobile')
            decision=info['decision']
            label=read_label(self.angle_labels,r)
            auto_angle=info['auto_angle']
            if r.get('split')=='train' and label is None:label=auto_angle
            if mode=='angles':
                if decision=='rejected' or r.get('mask_review')=='REJECTED' or label is not None:continue
            elif mode!='all' and decision!=mode:continue
            q=r.get('weak_mask_quality',{})
            rows.append(dict(id=ident,group=r.get('group',''),title=r.get('title',''),
                author=r.get('author',''),license=r.get('license',''),provider=r.get('provider',''),
                source_page=r.get('source_page','') if str(r.get('source_page','')).startswith('https://commons.wikimedia.org/') else '',
                resolution=q.get('target_resolution',256),split=r.get('split',''),
                mask_review=r.get('mask_review',''),decision=decision,reason=review.get('reason',info['auto'].get('reason','')),angle_index=label,
                cfv_angle=auto_angle,angle_source='human' if read_label(self.angle_labels,r) is not None else 'cfv' if auto_angle is not None else 'unknown',decision_source=info['decision_source']))
        return dict(total=len(rows),items=rows[offset:offset+limit],offset=offset)
    def accept_pending(self,group=None):
        if group is not None and (not isinstance(group,str) or not group or len(group)>250):
            raise ValueError('Groupe invalide')
        rows=self.records()
        count=0
        for ident,r in rows.items():
            if group is not None and r.get('group')!=group:continue
            if cfv_effective(r,self.local/'mobile')['decision']!='pending':continue
            self.review(ident,'accepted','')
            count+=1
        return {'accepted':count}
    def reference_groups(self,offset=0,limit=10,mode='pending'):
        data=self.reference_list(0,100000,'all')['items']
        groups={}
        for row in data:groups.setdefault(row['group'],[]).append(row)
        result=[]
        for group,items in groups.items():
            pending=sum(r['decision']=='pending' for r in items)
            if mode=='angles':
                items=[r for r in items if r['angle_index'] is None and r['decision']!='rejected' and r['mask_review']!='REJECTED']
                if not items:continue
                pending=sum(r['decision']=='pending' for r in items)
            elif mode!='all' and not any(r['decision']==mode for r in items):continue
            result.append(dict(group=group,total=len(items),pending=pending,items=items))
        return dict(total=len(result),items=result[offset:offset+limit],offset=offset,angle_options=angle_options(),cfv=cfv_json(self.local/'mobile'/'cfv-auto'/'status.json'))
    def thumbnail(self,ident,original=False):
        if not ID.fullmatch(ident):return None
        r=self.records().get(ident)
        if not r:return None
        p=safe_file(self.cache,r.get('file' if original else 'weak_mask'))
        if not p:return None
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGBA')
            im.thumbnail((640,640),Image.Resampling.LANCZOS)
            bg=Image.new('RGBA',im.size,(45,50,59,255));bg.alpha_composite(im)
            out=io.BytesIO();bg.convert('RGB').save(out,format='JPEG',quality=84)
            return out.getvalue()
    def review(self,ident,decision,reason):
        if not isinstance(ident,str) or not ID.fullmatch(ident) or decision not in ('accepted','rejected','pending'):raise ValueError('Décision invalide')
        r=self.records().get(ident)
        if not r:raise ValueError('Référence inconnue')
        if decision=='rejected' and reason not in REASONS:raise ValueError('Motif requis')
        record=dict(id=ident,decision=decision,reason=reason if decision=='rejected' else '',
                    sha256=r.get('sha256',''),updated=time.time())
        atomic_json(self.reviews/(ident+'.json'),record)
        return record
    def label_angle(self,ident,index):
        if not isinstance(ident,str) or not ID.fullmatch(ident):raise ValueError('Référence invalide')
        if index is not None and not valid_index(index):raise ValueError('Angle invalide')
        row=self.records().get(ident)
        if not row or not isinstance(row.get('sha256'),str) or not HEX.fullmatch(row['sha256']):raise ValueError('Référence indisponible')
        if index is not None and (self.decision(ident).get('decision')=='rejected' or row.get('mask_review')=='REJECTED'):
            raise ValueError('Référence exclue')
        data={'id':ident,'sha256':row['sha256'],'angle':index,'updated':time.time()}
        atomic_json(self.angle_labels/(ident+'.json'),data)
        return {'id':ident,'angle_index':index}
    def preview_options(self):
        groups={}
        for ident,row in self.records().items():
            group=row.get('group')
            if not isinstance(group,str) or not group or len(group)>250:continue
            if row.get('mask_review')=='REJECTED' or self.decision(ident).get('decision')=='rejected':continue
            if not safe_file(self.cache,row.get('weak_mask')):continue
            groups[group]=groups.get(group,0)+1
        return [dict(group=g,count=n) for g,n in sorted(groups.items())]
    def preview_selection(self):
        request=read_json(self.local/'mobile'/'preview-choice.json',{})
        result=read_json(self.local/'mobile'/'preview-result.json',{})
        return {'request':request,'result':result,'pending':bool(request.get('id') and request.get('id')!=result.get('request_id'))}
    def select_preview(self,mode,group=None):
        if mode not in ('auto','next','group'):raise ValueError('Mode invalide')
        if mode=='group':
            if not isinstance(group,str) or group not in {v['group'] for v in self.preview_options()}:
                raise ValueError('Véhicule indisponible')
        request={'id':secrets.token_hex(16),'mode':mode,'group':group if mode=='group' else None}
        atomic_json(self.local/'mobile'/'preview-choice.json',request)
        return self.preview_selection()
    def preview_id(self):
        p=safe_file(self.preview,'index.html')
        return digest(p.read_bytes()) if p else None
    def gallery(self):
        p=safe_file(self.preview,'index.html')
        if not p:return {'preview_id':None,'views':[]}
        raw=p.read_bytes()
        if len(raw)>32*1024*1024:raise ValueError('Aperçu trop volumineux')
        parser=GalleryParser();parser.feed(raw.decode('utf-8'))
        views=sorted(parser.views,key=lambda v:v['view'])
        if [v['view'] for v in views] not in (list(range(1,10)),list(range(1,21))):views=[]
        return {'preview_id':digest(raw),'views':views}
    def report(self,view,reason,preview_id):
        if type(view) is not int or not 1<=view<=20 or reason not in VIEW_REASONS:raise ValueError('Signalement invalide')
        gallery=self.gallery()
        if not isinstance(preview_id,str) or not HEX.fullmatch(preview_id) or gallery['preview_id']!=preview_id or not gallery['views'] or view>len(gallery['views']):
            raise ValueError('Aperçu actualisé : rechargez avant de signaler')
        ident=secrets.token_hex(16);item=gallery['views'][view-1]
        image=base64.b64decode(item['image'].split(',',1)[1],validate=True)
        self.feedback.mkdir(parents=True,exist_ok=True)
        filename=ident+'.png';tmp=self.feedback/(ident+'.tmp')
        try:
            tmp.write_bytes(image);os.replace(tmp,self.feedback/filename)
            atomic_json(self.feedback/(ident+'.json'),dict(preview_id=preview_id,view=view,label=item['label'],reason=reason,updated=time.time(),image=filename))
        finally:tmp.unlink(missing_ok=True)
        return {'saved':True}
    def pause_requested(self):
        return bool(read_json(self.local/'mobile'/'control.json',{}).get('pause_requested',False))
    def control(self,action):
        if action not in ('pause','resume'):raise ValueError('Action invalide')
        state=dict(pause_requested=action=='pause',updated=time.time())
        atomic_json(self.local/'mobile'/'control.json',state)
        return state
    def status(self):
        s=read_json(self.local/'training-dashboard.json',{})
        report=read_json(self.local/'v6-2k-weights'/'report.json',{})
        calibration=read_json(self.local/'v6-2k-weights'/'mesh-calibrated-report.json',{})
        if not isinstance(calibration,dict):calibration={}
        calibration={k:calibration[k] for k in ('steps','cycle','validation_iou','validation_count','parameters','fine_steps','teacher_steps','fine_iou','fine_validation_step','turbo_batch','turbo_updates','turbo_retries','turbo_seconds','turbo_examples_hour') if k in calibration}
        # Only named aggregate fields; never expose local paths, raw logs or secrets.
        d=s.get('data',{});m=report.get('metrics',{})
        worker=read_json(self.local/'worker.json',{})
        collection=read_json(self.local/'v4-auto'/'parallel-collection.json',{})
        if not isinstance(collection,dict) or not isinstance(worker,dict) or not worker.get('run_id') or worker.get('run_id')!=collection.get('run_id'):
            collection={}
        teachers=read_json(self.local/'teachers-v1'/'status.json',{})
        if not isinstance(teachers,dict) or not isinstance(worker,dict) or not worker.get('run_id') or teachers.get('run_id')!=worker.get('run_id'):teachers={}
        teachers={k:teachers[k] for k in ('phase','cached','updated','error') if k in teachers}
        allowed=('status','done','total','accepted','retry_at','updated')
        acquisition={k:collection[k] for k in allowed if k in collection}
        keys=('status','phase','stage','cycle','batch','batches','weak_photos','weak_models',
              'weak_validation','photo_gate','photo_hr_2k_steps','photo_pose_accuracy','train_loss','validation_loss',
              'collection_status','wait_seconds','collection_retry_seconds','collection_candidates_done','collection_candidates_total','collection_accepted','turbo_batch','turbo_workers','turbo_prefetch','turbo_retries','turbo_photo_updates','turbo_peak_mib','turbo_examples_hour')
        metrics=('metrics_version','heldout_loss','diversity','detail','texture_ratio','iou','rgb_error',
                 'pose_accuracy','hr_2k_steps','hr_val_count','hr_loss','hr_baseline','lpips','dino','passed_fraction','real_angle_count','real_angle_groups','real_angle_accuracy','gallery_iou','top_iou','gallery_order',
                 'pose_count','heldout_groups','heldout_count','hr_val_groups','joint_hr_2k_steps','parameters','intact_gallery_fraction','teacher_updates','rich_designs','observed_detail_error','observed_detail_count','novel_detail_error','novel_detail_count','sharpness_error','structure_error','blob_score','observed_sharpness_error','observed_structure_error','observed_blob_score','turbo_photo_batch','turbo_photo_updates','turbo_photo_examples','turbo_photo_seconds','turbo_examples_hour','turbo_oom_retries','turbo_peak_mib','turbo_workers','turbo_prefetch')
        return dict(teachers=teachers,mesh_calibration=calibration,collection=acquisition,data={k:d[k] for k in keys if k in d},metrics={k:m[k] for k in metrics if k in m},
                    updated=s.get('updated'),age=max(0,int(time.time()-(self.local/'training-dashboard.json').stat().st_mtime)) if (self.local/'training-dashboard.json').is_file() else None,
                    report_cycle=report.get('cycle'),candidate_photo_ready=report.get('candidate_photo_ready'),
                    photo_ready=bool(report.get('photo_ready')),preview_id=self.preview_id(),pause_requested=self.pause_requested(),
                    has_2k=bool(safe_file(self.preview,'photo-2k.png')),has_mesh=bool(safe_file(self.preview,'brouillon.glb')))

class Handler(BaseHTTPRequestHandler):
    server_version='ColorShiftMobile/1'
    def setup(self):
        super().setup();self.connection.settimeout(20)
    def log_message(self,fmt,*args):pass  # No credentials or private URLs in access logs.
    def host(self):
        h=self.headers.get('Host','').lower()
        if h in ('127.0.0.1:'+str(self.server.server_port),'localhost:'+str(self.server.server_port)):return h
        return h if re.fullmatch(r'[a-z0-9-]+(?:\.[a-z0-9-]+)+\.ts\.net(?::(?:443|8443))?',h) else ''
    def authenticated(self):
        try:
            jar=SimpleCookie(self.headers.get('Cookie',''))
            session=getattr(self.server,'reload_session',None)
            expected=session.token if session is not None else self.server.session
            return hmac.compare_digest(jar['cs_session'].value.encode('utf-8'),expected.encode('utf-8'))
        except (KeyError,ValueError,CookieError):return False
    def send_data(self,status,data,mime='application/json; charset=utf-8',cookie=None,preview=False):
        if not isinstance(data,bytes):data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('X-Frame-Options','SAMEORIGIN' if preview else 'DENY')
        self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self'"+(" 'unsafe-inline'" if preview else "")+"; style-src 'self'"+(" 'unsafe-inline'" if preview else "")+"; img-src 'self' data:; connect-src 'self'; manifest-src 'self'; frame-src 'self'; frame-ancestors "+("'self'" if preview else "'none'")+"; base-uri 'none'; form-action 'self'")
        if cookie:self.send_header('Set-Cookie',cookie)
        self.end_headers();self.wfile.write(data)
    def error(self,status,message):self.send_data(status,{'error':message})
    def do_GET(self):
        try:
            if not self.host():return self.error(403,'Hôte interdit')
            url=urlsplit(self.path);path=url.path
            static={'/':'index.html','/app.js':'app.js','/style.css':'style.css','/manifest.webmanifest':'manifest.webmanifest','/icon.svg':'icon.svg'}
            types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.webmanifest':'application/manifest+json','.svg':'image/svg+xml'}
            if path=='/apple-touch-icon.png':return self.send_data(200,app_icon(),'image/png')
            if path in static:
                p=ASSETS/static[path]
                return self.send_data(200,p.read_bytes(),types[p.suffix])
            if not self.authenticated():return self.error(401,'Connexion requise')
            store=self.server.store
            if path=='/api/status':
                state=store.status();programs=getattr(self.server,'programs',None)
                state['programs']=programs.status() if programs else {'available':False}
                return self.send_data(200,state)
            if path=='/api/gallery':return self.send_data(200,store.gallery())
            if path=='/api/preview-choice':return self.send_data(200,{**store.preview_selection(),'options':store.preview_options()})
            if path=='/api/reference-pilot':return self.send_data(200,store.reference_pilot())
            if path=='/api/reference-groups':
                q=parse_qs(url.query);offset=max(0,min(100000,int(q.get('offset',['0'])[0])))
                mode=q.get('mode',['pending'])[0]
                if mode not in ('all','pending','accepted','rejected','angles'):raise ValueError('Filtre invalide')
                return self.send_data(200,store.reference_groups(offset,10,mode))
            if path=='/api/references':
                q=parse_qs(url.query);offset=max(0,min(100000,int(q.get('offset',['0'])[0])))
                mode=q.get('mode',['pending'])[0]
                if mode not in ('all','pending','accepted','rejected','angles'):raise ValueError('Filtre invalide')
                return self.send_data(200,store.reference_list(offset,20,mode))
            if path.startswith('/api/thumb/'):
                ident=path.removeprefix('/api/thumb/')
                data=store.thumbnail(ident,parse_qs(url.query).get('original')==['1'])
                return self.send_data(200,data,'image/jpeg') if data else self.error(404,'Image indisponible')
            if path in ('/preview/index.html','/preview/photo-2k.png','/preview/brouillon.glb','/preview/reference-pilot.html'):
                name=path.rsplit('/',1)[1];p=safe_file(store.preview,name)
                if not p:return self.error(404,'Aperçu indisponible')
                mime={'index.html':'text/html; charset=utf-8','reference-pilot.html':'text/html; charset=utf-8','photo-2k.png':'image/png','brouillon.glb':'model/gltf-binary'}[name]
                return self.send_data(200,p.read_bytes(),mime,preview=True)
            return self.error(404,'Page inconnue')
        except (ValueError,TypeError):self.error(400,'Requête invalide')
        except OSError:self.error(503,'Données momentanément indisponibles')
    def do_POST(self):
        try:
            host=self.host()
            if not host or self.headers.get('Origin') not in ('https://'+host,'http://'+host if not host.endswith('.ts.net') and '.ts.net:' not in host else '') or self.headers.get('X-CS-Request')!='1':
                return self.error(403,'Origine interdite')
            if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.error(415,'JSON requis')
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=4096:return self.error(400,'Taille invalide')
            data=json.loads(self.rfile.read(size))
            if not isinstance(data,dict):raise ValueError('JSON invalide')
            if self.path=='/api/login':
                password=data.get('password')
                if not isinstance(password,str) or not hmac.compare_digest(password,self.server.password):
                    time.sleep(.75);return self.error(401,'Code incorrect')
                secure='; Secure' if '.ts.net' in host else ''
                session=getattr(self.server,'reload_session',None)
                token=session.token if session is not None else self.server.session
                return self.send_data(200,{'ok':True},cookie='cs_session='+token+'; Path=/; HttpOnly; SameSite=Strict'+secure)
            if not self.authenticated():return self.error(401,'Connexion requise')
            if self.path=='/api/logout':
                session=getattr(self.server,'reload_session',None)
                if session is not None:session.rotate()
                else:self.server.session=secrets.token_urlsafe(32)
                secure='; Secure' if '.ts.net' in host else ''
                return self.send_data(200,{'ok':True},cookie='cs_session=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0'+secure)
            if self.path=='/api/program':
                programs=getattr(self.server,'programs',None)
                if programs is None:return self.error(503,'Pilotage indisponible')
                return self.send_data(202,programs.submit(data.get('action')))
            if self.path=='/api/preview-choice':return self.send_data(202,self.server.store.select_preview(data.get('mode'),data.get('group')))
            if self.path=='/api/control':return self.send_data(200,self.server.store.control(data.get('action')))
            if self.path=='/api/accept-pending':
                if data.get('confirm') is not True:raise ValueError('Confirmation requise')
                return self.send_data(200,self.server.store.accept_pending(data.get('group')))
            if self.path=='/api/angle-label':return self.send_data(200,self.server.store.label_angle(data.get('id'),data.get('angle')))
            if self.path=='/api/review':return self.send_data(200,self.server.store.review(data.get('id'),data.get('decision'),data.get('reason')))
            if self.path=='/api/feedback':return self.send_data(200,self.server.store.report(data.get('view'),data.get('reason'),data.get('preview_id')))
            return self.error(404,'Action inconnue')
        except ProgramError as exc:self.error(409,str(exc))
        except (ValueError,TypeError):self.error(400,'Action invalide ou aperçu périmé')
        except OSError:self.error(503,'Écriture locale indisponible')

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    server.store=Store();supervisor_secret=os.environ.pop('CS_MOBILE_PASSWORD',None)
    server.password=supervisor_secret or secrets.token_urlsafe(18)
    server.session=secrets.token_urlsafe(32)
    if supervisor_secret and os.environ.get('CS_MOBILE_SUPERVISED')=='1':
        server.reload_session=ReloadSession(supervisor_secret,LOCAL/'mobile'/'session-epoch.json')
    restart=[False]
    def reload_server():
        if os.environ.get('CS_MOBILE_SUPERVISED')=='1':
            restart[0]=True;server.shutdown()
    server.programs=Programs(ENGINE.parent,LOCAL,reload_server if os.environ.get('CS_MOBILE_SUPERVISED')=='1' else None)
    print('ColorShift Mobile : http://127.0.0.1:'+str(a.port),flush=True)
    print('Code de connexion (privé, valable pour cette session) : '+server.password,flush=True)
    print('Accès distant : Tailscale Serve uniquement. Ne pas utiliser Funnel.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
    return 75 if restart[0] else 0
if __name__=='__main__':raise SystemExit(main())
