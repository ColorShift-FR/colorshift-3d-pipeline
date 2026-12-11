"""Automatic CFV suggestions, separate from human labels and validation truth."""
import json,os,sys,time,threading,re,subprocess,faulthandler,traceback
from pathlib import Path
from cs_angle_labels import ID,HASH
from cs_cfv_orientation import PROTOCOL,ANGLES,propose,quality_check,load_or_train
from cs_aux_worker import AuxWorker

ROOT=Path(__file__).resolve().parents[1]
MOBILE=ROOT/'local'/'mobile'
AUTO=MOBILE/'cfv-auto'
STATUS=AUTO/'status.json'

def read_json(path):
    try:
        d=json.loads(Path(path).read_text(encoding='utf-8'))
        return d if isinstance(d,dict) else {}
    except (OSError,ValueError):return {}

def valid_row(row):
    return all(isinstance(row.get(k),str) and pattern.fullmatch(row[k]) for k,pattern in (('id',ID),('sha256',HASH),('weak_mask_sha256',HASH)))

def read_prediction(root,row):
    if not valid_row(row):return {}
    d=read_json(Path(root)/(row['id']+'.json'))
    if d.get('protocol')!=PROTOCOL or d.get('id')!=row['id'] or d.get('sha256')!=row['sha256'] or d.get('mask_sha256')!=row['weak_mask_sha256']:return {}
    if d.get('angle') is not None and (type(d['angle']) is not int or d['angle'] not in ANGLES):return {}
    if d.get('decision') not in ('accepted','rejected','pending'):return {}
    return d

def human_record(root,row):
    ident=row.get('id');sha=row.get('sha256')
    if not isinstance(ident,str) or not ID.fullmatch(ident) or not isinstance(sha,str) or not HASH.fullmatch(sha):return {}
    d=read_json(Path(root)/(ident+'.json'))
    return d if d.get('id')==row['id'] and d.get('sha256')==row['sha256'] else {}

def effective(row,root):
    root=Path(root)
    auto=read_prediction(root/'cfv-auto',row)
    review=human_record(root/'reviews',row)
    label=human_record(root/'angle-labels',row)
    decision=review.get('decision',auto.get('decision','pending'))
    if decision not in ('accepted','rejected','pending'):decision='pending'
    # A human null label explicitly suppresses automatic angle assignment.
    a=auto.get('angle') if not label and decision!='rejected' else None
    return dict(auto=auto,decision=decision,decision_source='human' if review else 'cfv' if auto else 'pending',
                auto_angle=a,manual_angle_override=bool(label))

def attach(rows,root):
    out=[]
    for row in rows:
        # Never change held-out validation composition, or use inferred labels
        # as ground truth. Manual labels are attached independently.
        if row.get('split')!='train':out.append(row);continue
        info=effective(row,root)
        if info['decision']=='rejected':continue
        out.append({**row,'cfv_angle':info['auto_angle'],'cfv_decision':info['decision'] if info['decision_source']=='cfv' else None,
                    'manual_angle_override':info['manual_angle_override']})
    return out

def record(row,result,qualified):
    d=dict(result)
    if not qualified:d['angle']=None
    if re.search(r'\b(top view|overhead view|bird.s.eye view|vue du dessus|vue de dessus|draufsicht)\b',str(row.get('title','')),re.I):
        d.update(angle=None,decision='pending',reason='top_not_supported')
    # Positive quality means existing acquisition checks + local technical
    # checks + a retained orientation, not certified absence of obstruction.
    if d.get('decision')=='pending' and d.get('reason')=='basic_quality_pass' and d.get('angle') in ANGLES:
        d['decision']='accepted';d['reason']='cfv_basic_pass'
    return {**d,'protocol':PROTOCOL,'id':row['id'],'sha256':row['sha256'],'mask_sha256':row['weak_mask_sha256'],'updated':time.time()}

def read_status():return read_json(STATUS)

class CFVWorker(AuxWorker):
    def __init__(self):
        super().__init__(Path(__file__).resolve(),'CFV corpus',read_status,self.failed,enabled=os.environ.get('COLORSHIFT_CFV_AUTO','1')!='0')
    def ensure(self):
        # Only supervise this worker's own child, not another Python process.
        # Timestamps of older runs are ignored; use monotonic elapsed time.
        if self.proc is not None and self.proc.poll() is None:
            now=time.monotonic()
            d=read_status()
            token=(d.get('phase'),d.get('updated')) if d.get('pid')==self.proc.pid else ('STARTUP',None)
            if getattr(self,'watch_pid',None)!=self.proc.pid or getattr(self,'watch_token',None)!=token:
                self.watch_pid=self.proc.pid;self.watch_token=token;self.watch_since=now
            phase=token[0]
            limit=900 if phase in ('SCANNING','DOWNLOAD_BACKBONE') else 300
            if now-self.watch_since>limit:
                print(f'CFV : aucune progression en {phase}, arret du processus CFV seulement.',flush=True)
                self.proc.terminate()
                try:self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill();self.proc.wait(timeout=5)
                if self.proc.stdin:self.proc.stdin.close()
                self.proc=None
                from cs_reference_download import save
                d.update(phase='ERROR',failed_phase=phase,error='CFV_PROGRESS_TIMEOUT',updated=time.time())
                try:save(STATUS,d)
                except OSError:pass
                self.next_launch=now+300
                return False
        return super().ensure()
    def failed(self,code):
        from cs_reference_download import save
        d=read_status()
        d.update(phase='ERROR',error=d.get('error') or 'EXIT_'+str(code),updated=time.time())
        try:save(STATUS,d)
        except OSError:pass

def run():
    from cs_parallel_collection import acquire_writer_lock
    from cs_reference_download import save
    from cs_random_references import valid_records,read_state,MIN_FREE
    import shutil
    AUTO.mkdir(parents=True,exist_ok=True)
    guard=acquire_writer_lock(AUTO/'writer.lock')
    if guard is None:
        print('CFV corpus : verrou deja occupe.',flush=True);return
    stop=threading.Event()
    def monitor():
        try:sys.stdin.buffer.read(1)
        finally:stop.set()
    threading.Thread(target=monitor,daemon=True).start()
    state={}
    def publish(phase,**extra):
        state.update(phase=phase,updated=time.time(),protocol=PROTOCOL,pid=os.getpid(),**extra)
        save(STATUS,state)
    try:
        # Reuse the qualified pilot checkpoint. Do not train a second model.
        folder=ROOT/'local'/'cfv-orientation-v1'
        while not stop.is_set() and not (folder/'orientation.pt').is_file():
            publish('WAITING_MODEL');stop.wait(15)
        if stop.is_set():return
        publish('LOADING',current_file='Import Torch / PIL')
        import torch
        from PIL import Image,ImageOps
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        with (AUTO/'loading-diagnostic.log').open('w',encoding='utf-8') as log:
            faulthandler.dump_traceback_later(120,repeat=True,file=log)
            try:loaded=load_or_train(folder,stop,publish)
            finally:faulthandler.cancel_dump_traceback_later()
        if loaded is None:return
        predict,metrics=loaded
        publish('SCANNING',qualified=bool(metrics['qualified']),error=None)
        while not stop.is_set():
            if shutil.disk_usage(AUTO).free<MIN_FREE:publish('DISK_LOW');stop.wait(60);continue
            # The original eligibility checks preserve licences, exclusions and hashes.
            publish('SCANNING',current_file='Verification des empreintes locales')
            rows=[r for r in valid_records(read_state()) if valid_row(r)]
            pending=[];counts=dict(total=len(rows),cached=0,angles=0,accepted=0,rejected=0,pending=0)
            def counted(d):
                counts['cached']+=1
                counts['angles']+=int(d.get('angle') is not None)
                counts[d['decision']]+=1
            for r in rows:
                d=read_prediction(AUTO,r)
                if d:counted(d)
                else:pending.append(r)
            publish('ANALYSING' if pending else 'READY',**counts)
            if not pending:stop.wait(30);continue
            # Bound scan work, keep every completed prediction across restarts.
            for row in pending:
                if stop.is_set():break
                try:
                    with Image.open(row['path']) as im:original=ImageOps.exif_transpose(im).convert('RGB')
                    with Image.open(row['target']) as im:
                        rgba=im.convert('RGBA');bg=Image.new('RGBA',rgba.size,(127,127,127,255));bg.alpha_composite(rgba);cut=bg.convert('RGB')
                    original.thumbnail((1024,1024));cut.thumbnail((1024,1024))
                    result=propose(*predict([original,cut,ImageOps.mirror(cut)]),quality_check(row,rgba),metrics['qualified'])
                    d=record(row,result,metrics['qualified'])
                    save(AUTO/(row['id']+'.json'),d);counted(d)
                except (OSError,ValueError,RuntimeError) as exc:
                    # An analysis failure is not a rejection of the photo.
                    d=record(row,dict(decision='pending',reason='analysis_error',angle=None),False)
                    save(AUTO/(row['id']+'.json'),d);counted(d)
                    print('CFV reference non analysee : '+type(exc).__name__,flush=True)
                publish('ANALYSING',**counts)
            stop.wait(1)
        publish('STOPPED')
    except Exception as exc:
        failed_phase=state.get('phase','UNKNOWN')
        publish('ERROR',error=type(exc).__name__,failed_phase=failed_phase)
        try:
            with (AUTO/'loading-diagnostic.log').open('a',encoding='utf-8') as log:traceback.print_exc(file=log)
        except OSError:pass
        print('CFV corpus : '+type(exc).__name__+' : '+str(exc)[:300],flush=True)
    finally:guard.close()

if __name__=='__main__':run()
