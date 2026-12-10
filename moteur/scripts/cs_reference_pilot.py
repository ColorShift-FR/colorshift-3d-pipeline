"""Read-only pilot for the local reference corpus. No automatic labels are applied."""
import hashlib,json,math,os,random,sys,threading,time
from cs_aux_worker import AuxWorker
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PILOT=ROOT/'local'/'mobile'/'reference-pilot.json'
MODEL='google/siglip2-base-patch16-224'
REVISION='ed64727e22d336be676408d199b488b79b2c62f5'
LIMIT=15
MODEL_FILES=('config.json','preprocessor_config.json','tokenizer_config.json','special_tokens_map.json','tokenizer.json','tokenizer.model','model.safetensors')
ANGLES=(0,16,14,17,3,18,15,19,20)
MIRROR=(0,7,6,5,4,3,2,1,8)
ANGLE_TEXT=(
    'a straight front view of a car, showing the headlights and grille',
    'a front three-quarter view of a car showing its front and its own left side',
    'a full side profile of the left side of a car, with the front pointing to the left',
    'a rear three-quarter view of a car showing its rear and its own left side',
    'a straight rear view of a car showing the taillights and trunk',
    'a rear three-quarter view of a car showing its rear and its own right side',
    'a full side profile of the right side of a car, with the front pointing to the right',
    'a front three-quarter view of a car showing its front and its own right side',
    'a directly overhead bird eye view of a car showing its roof from vertically above',
)
QUALITY_TEXT=(
    'a sharp photograph of one complete exterior passenger car with all its body and wheels visible',
    'a cropped photograph of a car with part of the body or wheels cut off',
    'a photograph of several cars overlapping or obscuring the main car',
    'a close-up of a car interior, dashboard, engine, wheel or single car part',
    'a blurry or heavily obstructed photograph of a car',
    'a drawing, diagram, toy model or computer generated car rather than a real car photograph',
)
REASONS=('complete','incomplete','multiple_vehicles','detail_or_interior','blurry_or_obscured','not_real_photo')
def top(scores):
    ordered=sorted(range(len(scores)),key=lambda i:scores[i],reverse=True)
    i,j=ordered[:2]
    return i,float(scores[i]-scores[j]),float(scores[i])

def propose(original,cut,flipped):
    """Scores are logits, margins are heuristic, not calibrated probabilities."""
    if any(len(s)!=15 or not all(math.isfinite(float(x)) for x in s) for s in (original,cut,flipped)):
        raise ValueError('Invalid model scores')
    a,margin,strength=top(cut[:9]);b,other_margin,other_strength=top(flipped[:9])
    q,qmargin,qstrength=top(original[9:]);cq,cqmargin,cqstrength=top(cut[9:])
    angle=ANGLES[a] if b==MIRROR[a] and min(margin,other_margin)>=.75 and min(strength,other_strength)>0 else None
    if q!=0 and qmargin>=1.5 and qstrength>0:
        decision='rejected';reason=REASONS[q]
    elif q==cq==0 and min(qmargin,cqmargin)>=.8 and min(qstrength,cqstrength)>0:
        decision='accepted';reason='complete'
    else:
        decision='pending';reason='uncertain_quality'
    if decision=='rejected':angle=None
    return dict(decision=decision,reason=reason,angle=angle,candidate_angle=ANGLES[a],
                mirror_agrees=b==MIRROR[a],angle_margin=round(min(margin,other_margin),3),
                quality_margin=round(min(qmargin,cqmargin),3))

def choose(rows,review_root,angle_root,limit=LIMIT):
    from cs_angle_labels import read_label
    def manual_review(r):
        try:return json.loads((review_root/(r['id']+'.json')).read_text(encoding='utf-8')).get('decision','pending')
        except (OSError,ValueError,AttributeError):return 'pending'
    pool=[r for r in rows if manual_review(r)!='rejected' and (manual_review(r)=='pending' or read_label(angle_root,r) is None)]
    rng=random.Random(771);rng.shuffle(pool)
    pool.sort(key=lambda r:manual_review(r)!='pending')
    chosen=[];groups=set()
    for r in pool:
        if r['group'] in groups:continue
        groups.add(r['group']);chosen.append(r)
        if len(chosen)>=limit:return chosen
    selected={r['id'] for r in chosen}
    chosen.extend(r for r in pool if r['id'] not in selected)
    return chosen[:limit]

def read_pilot(path=PILOT):
    try:
        d=json.loads(Path(path).read_text(encoding='utf-8'))
        if isinstance(d,dict) and d.get('schema')==1 and d.get('model')==MODEL and d.get('revision')==REVISION and isinstance(d.get('items'),list):return d
    except (OSError,ValueError):pass
    return {}

def write_report(state,rows):
    """Private offline report. Images are embedded from verified local records."""
    import base64,html,io
    from PIL import Image,ImageOps
    from cs_angle_labels import options
    esc=lambda x:html.escape(str(x),quote=True)
    names={x['index']:x['label'] for x in options()}
    phases={'IMPORTING':'Initialisation des bibliotheques','DOWNLOADING':'Telechargement des fichiers du professeur','LOADING':'Chargement du professeur en memoire','SCANNING':'Lecture du corpus','ANALYSING':'Analyse en cours','READY':'Test termine','PAUSED':'Interrompu : reprise au prochain lancement','ERROR':'Erreur du professeur','NO_REFERENCES':'Aucune reference admissible'}
    decisions={'accepted':'Accepter','rejected':'Refuser','pending':'A controler','waiting':'Analyse en attente'}
    reasons={'not_analysed':'Aucun avis IA pour le moment','complete':'Vehicule complet','incomplete':'Vehicule potentiellement coupe','multiple_vehicles':'Plusieurs vehicules','detail_or_interior':'Detail ou interieur','blurry_or_obscured':'Flou ou obstruction','not_real_photo':'Photo reelle incertaine','uncertain_quality':'Qualite incertaine','reference_changed':'Reference modifiee'}
    def image(path,label):
        try:
            with Image.open(path) as im:
                im=ImageOps.exif_transpose(im).convert('RGBA');im.thumbnail((480,480))
                bg=Image.new('RGBA',im.size,(45,50,59,255));bg.alpha_composite(im)
                buf=io.BytesIO();bg.convert('RGB').save(buf,format='JPEG',quality=84)
            return '<figure><img alt="'+esc(label)+'" src="data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')+'"><figcaption>'+esc(label)+'</figcaption></figure>'
        except (OSError,ValueError):return '<p>Image indisponible</p>'
    cards=[]
    results={x['id']:x for x in state.get('items',[])}
    selected=state.get('selection',state.get('items',[]))[:LIMIT]
    for i,sel in enumerate(selected,1):
        item=results.get(sel['id'],{**sel,'decision':'waiting','reason':'not_analysed','angle':None})
        row=rows.get(item['id'])
        if not row or row.get('sha256')!=item.get('sha256') or row.get('weak_mask_sha256')!=item.get('mask_sha256'):continue
        angle='Non analyse' if item.get('decision')=='waiting' else 'Non applicable' if item.get('decision')=='rejected' else names.get(item.get('angle'),'Incertain apres analyse')
        candidate=names.get(item.get('candidate_angle'),'')
        hypothesis='<p>Hypothese non retenue : '+esc(candidate)+'</p>' if item.get('angle') is None and candidate and item.get('decision')!='rejected' else ''
        cards.append('<article><h2>'+str(i)+' · '+esc(row['group'])+'</h2><p>'+esc(row.get('title',''))+'</p><div class="pair">'+image(row['path'],'Original')+image(row['target'],'Detourage')+'</div><h3>'+esc(decisions.get(item.get('decision'),'Inconnu'))+' · '+esc(angle)+'</h3><p>'+esc(reasons.get(item.get('reason'),item.get('reason',''))) + (' · miroir : '+('coherent' if item.get('mirror_agrees') else 'non confirme') if isinstance(item.get('mirror_agrees'),bool) else '')+'</p>'+hypothesis+'</article>')
    phase=state.get('phase','SCANNING')
    refresh='<meta http-equiv="refresh" content="10">' if phase in ('SCANNING','IMPORTING','DOWNLOADING','LOADING','ANALYSING') else ''
    body='<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'+refresh+'<title>ColorShift | Test IA</title><style>body{background:#101319;color:#e9edf4;font:16px system-ui;margin:20px auto;padding:16px;max-width:1100px}a{color:#a9c7ff}article{background:#202632;padding:16px;margin:16px 0;border-radius:12px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}figure{margin:0}img{width:100%;height:220px;object-fit:contain;background:#313743}h2{font-size:19px}</style></head><body><a href="index.html">Retour a l atelier</a><h1>Test IA : 15 references</h1><p>'+esc(phases.get(phase,phase))+' · '+str(len(state.get('items',[])))+' / '+str(len(state.get('selection',[])) or LIMIT)+' photos</p><p>Aucune proposition appliquee. Les angles sont des estimations.</p>'
    if phase=='DOWNLOADING':
        body+='<p>Fichiers disponibles : '+str(state.get('files_done',0))+' / '+str(len(MODEL_FILES))+' · '+esc(state.get('current_file',''))+'</p><p>Le fichier principal pese environ 1,5 Go ; ce compteur porte sur les fichiers, pas les octets. Les fichiers deja telecharges sont reutilises.</p>'
    body+='<p>Derniere mise a jour : '+esc(time.strftime('%H:%M:%S',time.localtime(state.get('updated',time.time()))))+'</p>'
    if state.get('error'):body+='<p>Erreur : '+esc(state['error'])+' · consulter la console locale.</p>'
    body+=''.join(cards)+'</body></html>'
    out=ROOT/'local'/'apprentissage'/'reference-pilot.html'
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.tmp');tmp.write_text(body,encoding='utf-8');tmp.replace(out)

class PilotWorker(AuxWorker):
    def __init__(self):
        self.rows={}
        super().__init__(Path(__file__).resolve(),'Test IA references',read_pilot,self.failed,complete=self.finished)
    def finished(self):
        return read_pilot().get('phase')=='READY' and (ROOT/'local'/'apprentissage'/'reference-pilot.html').is_file()
    def observe_rows(self,rows):
        self.rows={r['id']:r for r in rows}
    def failed(self,code):
        from cs_reference_download import save
        d=read_pilot()
        d.setdefault('items',[])
        d.update(schema=1,model=MODEL,revision=REVISION,phase='ERROR',error=d.get('error') or 'EXIT_'+str(code),updated=time.time())
        try:
            save(PILOT,d)
            if self.rows:write_report(d,self.rows)
        except (OSError,ValueError,TypeError,KeyError):pass

def run(standalone=False):
    from cs_parallel_collection import acquire_writer_lock
    from cs_reference_download import save
    from cs_random_references import valid_records,read_state
    guard=acquire_writer_lock(PILOT.with_suffix('.lock'))
    if guard is None:
        print('Test IA references : verrou deja occupe. Arreter le moteur avant le test independant.',flush=True);return 3
    stop=threading.Event()
    def monitor():
        try:sys.stdin.buffer.read(1)
        finally:stop.set()
    if not standalone:threading.Thread(target=monitor,daemon=True).start()
    state=read_pilot();state.setdefault('items',[]);by_id={}
    def publish(phase,error=None,**extra):
        state.update(schema=1,model=MODEL,revision=REVISION,phase=phase,updated=time.time(),error=error,**extra)
        save(PILOT,state)
        try:write_report(state,by_id)
        except (OSError,ValueError) as exc:print('Rapport local : '+type(exc).__name__+' : '+str(exc)[:200],flush=True)
    try:
        completed=state.get('phase')=='READY'
        if not completed:
            publish('SCANNING');print('Test IA : verification des references locales.',flush=True)
        rows=valid_records(read_state())
        by_id={r['id']:r for r in rows}
        if completed:write_report(state,by_id);print('Test IA deja termine : rapport actualise.',flush=True);return 0
        if 'selection' not in state:
            picked=choose(rows,PILOT.parent/'reviews',PILOT.parent/'angle-labels')
            if not picked:state['items']=[];publish('NO_REFERENCES');return 2
            state['selection']=[dict(id=r['id'],sha256=r['sha256'],mask_sha256=r['weak_mask_sha256']) for r in picked]
            state['items']=[]
        publish('IMPORTING');print('Test IA : initialisation Torch/Transformers.',flush=True)
        import torch
        from PIL import Image,ImageOps
        from transformers import AutoModel,AutoProcessor
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        from huggingface_hub import hf_hub_download
        # Download/cache each pinned file explicitly. Model loading is then
        # entirely offline; the UI distinguishes network from RAM loading.
        for i,name in enumerate(MODEL_FILES):
            if stop.is_set():publish('PAUSED');return
            publish('DOWNLOADING',files_done=i,current_file=name)
            print(f'Test IA : fichier {i+1}/{len(MODEL_FILES)} {name}',flush=True)
            try:
                hf_hub_download(repo_id=MODEL,revision=REVISION,filename=name,local_files_only=True)
            except FileNotFoundError:
                hf_hub_download(repo_id=MODEL,revision=REVISION,filename=name,etag_timeout=10)
        if stop.is_set():publish('PAUSED');return
        publish('LOADING',files_done=len(MODEL_FILES),current_file='');print('Test IA : chargement SigLIP 2 en memoire.',flush=True)
        processor=AutoProcessor.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False,local_files_only=True)
        model=AutoModel.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False,use_safetensors=True,local_files_only=True).eval()
        done={x['id'] for x in state['items']}
        publish('ANALYSING')
        for sel in state['selection']:
            if stop.is_set():publish('PAUSED');return
            if sel['id'] in done:continue
            r=by_id.get(sel['id'])
            if not r or r['sha256']!=sel['sha256'] or r['weak_mask_sha256']!=sel['mask_sha256']:
                result=dict(decision='pending',reason='reference_changed',angle=None,candidate_angle=None)
            else:
                with Image.open(r['path']) as im:original=ImageOps.exif_transpose(im).convert('RGB')
                with Image.open(r['target']) as im:
                    rgba=im.convert('RGBA');bg=Image.new('RGBA',rgba.size,(127,127,127,255));bg.alpha_composite(rgba);cut=bg.convert('RGB')
                original.thumbnail((1024,1024));cut.thumbnail((1024,1024))
                inputs=processor(text=list(ANGLE_TEXT+QUALITY_TEXT),images=[original,cut,ImageOps.mirror(cut)],padding='max_length',max_length=64,truncation=True,return_tensors='pt')
                with torch.inference_mode():scores=model(**inputs).logits_per_image.float().tolist()
                result=propose(*scores)
            state['items'].append({**sel,**result});publish('ANALYSING')
            print(f"Test IA : {len(state['items'])}/{len(state['selection'])} analysees.",flush=True)
        publish('READY')
        print('Test IA references : '+str(len(state['items']))+' propositions disponibles dans Mobile ; aucune appliquee.',flush=True)
        return 0
    except Exception as exc:
        publish('ERROR',type(exc).__name__,failed_phase=state.get('phase','UNKNOWN'))
        print('Test IA references indisponible : '+type(exc).__name__+' : '+str(exc)[:400],flush=True)
        if standalone:
            import traceback
            traceback.print_exc()
        return 1
    finally:guard.close()

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--standalone',action='store_true');args=parser.parse_args()
    sys.exit(run(standalone=args.standalone) or 0)
