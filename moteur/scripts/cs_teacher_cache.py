"""Teacher targets only: no external generation, no photo uploads, no validation labels."""
import os,sys,time,json,re,threading
from cs_aux_worker import AuxWorker
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'local'/'teachers-v1'
DINO='facebook/dinov2-small'
DEPTH='depth-anything/Depth-Anything-V2-Small-hf'
DINO_REV='ed25f3a31f01632728cabb09d1542f84ab7b0056'
DEPTH_REV='b4769fd619394250528294b658587285526fab1c'
def target_path(row,root=CACHE):
    key=row.get('weak_mask_sha256','')
    if not isinstance(key,str) or not re.fullmatch('[a-f0-9]{64}',key):return None
    return root/(key+'.npz')

def read_targets(row,root=CACHE):
    p=target_path(row,root)
    if p is None:return None
    try:
        with np.load(p,allow_pickle=False) as f:
            a,b=f['features'],f['depth']
        if a.shape!=(384,16,16) or b.shape!=(1,64,64) or not np.isfinite(a).all() or not np.isfinite(b).all():return None
        return torch.from_numpy(a.astype(np.float32)),torch.from_numpy(b.astype(np.float32))
    except (OSError,ValueError,KeyError):return None

def distill(model,row,target,device):
    if model.teacher_heads is None or row.get('split')!='train':return None
    cached=read_targets(row)
    if cached is None:return None
    from photo.data_v5 import reference
    image=F.interpolate(target[None],size=(512,512),mode='bilinear',align_corners=False,antialias=True)[0].to(device)
    maps=model.encode_maps(reference(image)[None])
    feat,depth=(v[None].to(device) for v in cached)
    p=F.interpolate(model.teacher_heads['features'](maps),size=(16,16),mode='bilinear',align_corners=False)
    mask=F.interpolate((image[3:4]+1)[None]/2,size=(16,16),mode='area')
    feature_loss=((1-F.cosine_similarity(p,feat,dim=1)[:,None])*mask).sum()/mask.sum().clamp_min(1)
    z=F.interpolate(model.teacher_heads['depth'](maps),size=(64,64),mode='bilinear',align_corners=False).sigmoid()
    mask=F.interpolate((image[3:4]+1)[None]/2,size=(64,64),mode='area')
    # Relative monocular depth, not metric distance or 3D truth.
    depth_loss=((z-depth).abs()*mask).sum()/mask.sum().clamp_min(1)
    return feature_loss+.5*depth_loss

def read_status():
    try:
        d=json.loads((CACHE/'status.json').read_text(encoding='utf-8'))
        return d if isinstance(d,dict) else {}
    except (OSError,ValueError):return {}

class TeacherWorker(AuxWorker):
    def __init__(self):
        super().__init__(Path(__file__).resolve(),'Professeurs DINO/Depth',read_status,self.failed,enabled=os.environ.get('COLORSHIFT_TEACHERS','1')!='0')
    def failed(self,code):
        from cs_reference_download import save
        d=read_status()
        token=os.environ.get('CS_WORKER_RUN_ID','')
        error=d.get('error') if d.get('run_id')==token else None
        d.update(phase='UNAVAILABLE',error=error or 'EXIT_'+str(code),updated=time.time(),run_id=token)
        try:save(CACHE/'status.json',d)
        except OSError:pass
    def prioritize(self,exercises):
        from cs_reference_download import save
        ids=[ex[1]['id'] for ex in exercises if ex[1].get('split')=='train']
        try:save(CACHE/'priority.json',{'ids':list(dict.fromkeys(ids))[:128]})
        except OSError:pass

def run():
    from cs_parallel_collection import acquire_writer_lock
    from cs_reference_download import save
    from cs_random_references import valid_records,read_state,MIN_FREE
    import shutil
    CACHE.mkdir(parents=True,exist_ok=True)
    guard=acquire_writer_lock(CACHE/'writer.lock')
    if guard is None:
        print('Professeurs : verrou deja occupe.',flush=True);return
    stop=threading.Event()
    def monitor():
        try:sys.stdin.buffer.read(1)
        finally:stop.set()
    threading.Thread(target=monitor,daemon=True).start()
    count=0
    def status(phase,count=None,error=None):
        save(CACHE/'status.json',dict(phase=phase,cached=count if count is not None else len(list(CACHE.glob('*.npz'))),updated=time.time(),run_id=os.environ.get('CS_WORKER_RUN_ID',''),dino=DINO,depth=DEPTH,error=error))
    def paused():
        try:return json.loads((ROOT/'local'/'mobile'/'control.json').read_text(encoding='utf-8')).get('pause_requested') is True
        except (OSError,ValueError,AttributeError):return False
    try:
        status('IMPORTING')
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        from transformers import AutoModel,AutoImageProcessor,AutoModelForDepthEstimation
        status('LOADING_DINO');print('Professeurs : chargement DINOv2.',flush=True)
        dino=AutoModel.from_pretrained(DINO,revision=DINO_REV,trust_remote_code=False,use_safetensors=True).eval()
        status('LOADING_DEPTH');print('Professeurs : chargement Depth Anything.',flush=True)
        depth_processor=AutoImageProcessor.from_pretrained(DEPTH,revision=DEPTH_REV,trust_remote_code=False)
        depth=AutoModelForDepthEstimation.from_pretrained(DEPTH,revision=DEPTH_REV,trust_remote_code=False,use_safetensors=True).eval()
        print('Professeurs : deux modeles charges, analyse locale.',flush=True)
        rows={};next_scan=0.;failed=set();cursor=0
        mean=torch.tensor([.485,.456,.406])[None,:,None,None];std=torch.tensor([.229,.224,.225])[None,:,None,None]
        while not stop.is_set():
            if paused():status('PAUSED');stop.wait(3);continue
            if shutil.disk_usage(CACHE).free<MIN_FREE:status('DISK_LOW');stop.wait(60);continue
            rank={}
            try:
                priority=json.loads((CACHE/'priority.json').read_text(encoding='utf-8')).get('ids',[])
                rank={ident:i for i,ident in enumerate(priority)}
            except (OSError,ValueError,TypeError,AttributeError):pass
            if time.monotonic()>=next_scan:
                status('SCANNING')
                state=read_state()
                raw=[r for r in state['records'] if r.get('split')=='train']
                live={r.get('id'):r for r in raw}
                # Verify current targets first, then a rotating bounded slice.
                # All records still pass the original hash/licence/manual checks.
                chosen=[live[i] for i in rank if i in live]
                if raw:
                    chosen.extend(raw[(cursor+i)%len(raw)] for i in range(min(128,len(raw))))
                    cursor=(cursor+128)%len(raw)
                unique={r['id']:r for r in chosen if 'id' in r}
                for ident in unique:rows.pop(ident,None)
                rows={i:r for i,r in rows.items() if i in live and live[i].get('weak_mask_sha256')==r.get('weak_mask_sha256')}
                for r in valid_records({**state,'records':list(unique.values())}):
                    if target_path(r) is not None:rows[r['id']]=r
                next_scan=time.monotonic()+30;failed.clear()
            pending=[r for r in rows.values() if not target_path(r).is_file() and r['id'] not in failed]
            count=sum(target_path(r).is_file() for r in rows.values())
            pending.sort(key=lambda r:rank.get(r['id'],len(rank)))
            status('ANALYSING' if pending else 'SCANNING',count)
            if not pending:stop.wait(5);continue
            for row in pending[:16]:
                if stop.is_set() or paused():break
                try:
                    import hashlib
                    with open(row['target'],'rb') as file:
                        if hashlib.file_digest(file,'sha256').hexdigest()!=row['weak_mask_sha256']:continue
                    with Image.open(row['target']) as source:
                        rgba=source.convert('RGBA');bg=Image.new('RGBA',rgba.size,(127,127,127,255));bg.alpha_composite(rgba)
                        rgb=bg.convert('RGB').resize((224,224),Image.Resampling.LANCZOS)
                    x=torch.from_numpy(np.array(rgb).copy()).permute(2,0,1)[None].float()/255
                    with torch.inference_mode():
                        f=dino(pixel_values=(x-mean)/std).last_hidden_state[:,1:]
                        if f.shape!=(1,256,384):raise ValueError('Teacher feature layout')
                        f=F.normalize(f,dim=-1).transpose(1,2).reshape(384,16,16)
                        d=depth(**depth_processor(images=rgb,return_tensors='pt')).predicted_depth[:,None]
                        d=F.interpolate(d,size=(64,64),mode='bilinear',align_corners=False)[0]
                        d=(d-d.min())/(d.max()-d.min()).clamp_min(1e-6)
                    a,b=f.numpy().astype(np.float16),d.numpy().astype(np.float16)
                    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite teacher target')
                    with open(row['target'],'rb') as file:
                        if hashlib.file_digest(file,'sha256').hexdigest()!=row['weak_mask_sha256']:continue
                    p=target_path(row);tmp=p.with_suffix('.tmp')
                    with tmp.open('wb') as out:np.savez_compressed(out,features=a,depth=b)
                    tmp.replace(p);count+=1;status('ANALYSING',count)
                except (OSError,ValueError,RuntimeError) as exc:
                    failed.add(row['id']);print('Reference professeur ignoree : '+type(exc).__name__,flush=True)
            stop.wait(1)
        status('STOPPED',count)
    except Exception as exc:
        status('UNAVAILABLE',error=type(exc).__name__)
        print('Professeurs indisponibles : '+type(exc).__name__+' : '+str(exc)[:400]+' ; apprentissage sans professeur continue.',flush=True)
    finally:guard.close()

if __name__=='__main__':run()
