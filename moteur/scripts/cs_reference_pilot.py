"""Read-only pilot for the local reference corpus. No automatic labels are applied."""
import hashlib,json,math,os,random,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PILOT=ROOT/'local'/'mobile'/'reference-pilot.json'
MODEL='google/siglip2-base-patch16-224'
REVISION='ed64727e22d336be676408d199b488b79b2c62f5'
LIMIT=15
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

class PilotWorker:
    def __init__(self):self.proc=None
    def __enter__(self):
        if read_pilot().get('phase')=='READY':return self
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','HF_HUB_DISABLE_TELEMETRY':'1','HF_HUB_DOWNLOAD_TIMEOUT':'30'}
        try:self.proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve())],stdin=subprocess.PIPE,env=env)
        except OSError:print('Test references indisponible ; apprentissage maintenu.',flush=True)
        return self
    def __exit__(self,*args):
        if self.proc is None:return
        try:self.proc.stdin.close()
        except OSError:pass
        try:self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:self.proc.terminate();self.proc.wait()

def run():
    from cs_parallel_collection import acquire_writer_lock
    from cs_reference_download import save
    from cs_random_references import valid_records,read_state
    guard=acquire_writer_lock(PILOT.with_suffix('.lock'))
    if guard is None:return
    stop=threading.Event()
    def monitor():
        try:sys.stdin.buffer.read(1)
        finally:stop.set()
    threading.Thread(target=monitor,daemon=True).start()
    state=read_pilot()
    def publish(phase,error=None):
        state.update(schema=1,model=MODEL,revision=REVISION,phase=phase,updated=time.time(),error=error)
        save(PILOT,state)
    try:
        if state.get('phase')=='READY':return
        rows=valid_records(read_state())
        by_id={r['id']:r for r in rows}
        if 'selection' not in state:
            picked=choose(rows,PILOT.parent/'reviews',PILOT.parent/'angle-labels')
            if not picked:state['items']=[];publish('NO_REFERENCES');return
            state['selection']=[dict(id=r['id'],sha256=r['sha256'],mask_sha256=r['weak_mask_sha256']) for r in picked]
            state['items']=[]
        publish('LOADING')
        import torch
        from PIL import Image,ImageOps
        from transformers import AutoModel,AutoProcessor
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        processor=AutoProcessor.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False)
        model=AutoModel.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False,use_safetensors=True).eval()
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
        publish('READY')
        print('Test IA references : '+str(len(state['items']))+' propositions disponibles dans Mobile ; aucune appliquee.',flush=True)
    except Exception as exc:
        publish('ERROR',type(exc).__name__)
        print('Test IA references indisponible : '+type(exc).__name__,flush=True)
    finally:guard.close()

if __name__=='__main__':run()
