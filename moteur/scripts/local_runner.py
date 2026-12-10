"""Local foreground worker. No asset upload or remote shell."""
import argparse,json,os,secrets,subprocess,sys,time
from pathlib import Path
from incidents import record,flush,classify
from cs_training_dashboard import update as dashboard
from cs_training_awake import TrainingAwake
from vehicle_catalog import choose,command,ready
ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/'local'
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['test','production','catalog','train','adddata','downloadrefs','registerrefs','prepare3d']);a=p.parse_args()
    os.chdir(ROOT);LOCAL.mkdir(exist_ok=True)
    folder=choose() if a.mode=='catalog' else ROOT/'source'
    if folder is None:return 2
    if a.mode=='catalog':a.mode='generation'
    lock=LOCAL/'worker.json'
    # Exclusive creation prevents concurrent launch. A stale lock is handled by the Windows stop script.
    proposed=os.environ.pop('CS_MOBILE_LAUNCH_ID','')
    run_id=proposed if len(proposed)==32 and all(c in '0123456789abcdef' for c in proposed) else secrets.token_hex(16)
    try:
        with lock.open('x',encoding='utf-8') as f: json.dump({'pid':os.getpid(),'script':str(Path(__file__).resolve()),'mode':a.mode,'run_id':run_id},f)
    except FileExistsError: print('Existing worker lock. Use outils/ARRETER.bat before restarting.');return 3
    started=time.monotonic();stamp=time.strftime('%Y%m%d-%H%M%S')
    out=ROOT/'experiments'/'runs'/('local-test-'+stamp)
    summary={'schema':1,'mode':a.mode,'status':'STARTED','release':'BLOCKED'}
    result=1
    awake=TrainingAwake()
    (LOCAL/'latest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    try:
        flush()
        env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1','CS_LOCAL_INCIDENTS':'1'}
        if a.mode=='train':
            if awake.acquire():print('Veille automatique suspendue pendant l entrainement. Ecran libre de s eteindre.',flush=True)
            elif os.name=='nt':print('Attention : demande anti-veille refusee par Windows.',flush=True)
            env['CS_TRAINING_SYNC']='1'
            env['CS_WORKER_RUN_ID']=run_id
            env['CS_WORKER_PID']=str(os.getpid())
            dashboard(force=True,reset=True,enabled=True,sync=False,status='RUNNING',phase='STARTUP',stage='both',accepted=0,rejected=0)
        if a.mode=='test':
            env['CS_SMOKE_DIR']=str(out)
            cmd=[sys.executable,'-u','scripts/smoke_blender.py']
        elif a.mode in ('downloadrefs','registerrefs'):
            cmd=[sys.executable,'-u','scripts/cs_reference_download.py','download' if a.mode=='downloadrefs' else 'register']
        elif a.mode=='prepare3d':
            cmd=[sys.executable,'-u','scripts/cs_prepare_3drealcar.py']
        elif a.mode=='adddata':
            cmd=[sys.executable,'-u','scripts/add_training_vehicle.py']
        elif a.mode=='train':
            cmd=[sys.executable,'-u','scripts/cs_v5_train.py']
        elif a.mode=='generation':
            name=json.loads((folder/'request.json').read_text(encoding='utf-8'))['name']
            cmd=[sys.executable,'-u','scripts/cs_v5_generate.py','--vehicle',name,'--folder',str(folder),'--interactive']
        else:
            cmd=command(folder)
        print('ColorShift: '+a.mode+' / '+env.get('CS_DEVICE','CPU'),flush=True)
        result=subprocess.call(cmd,env=env)
        if a.mode=='test' and result!=0: record('worker','WORKER_FAILED')
        if a.mode=='production' and result not in (0,2): record('worker','WORKER_FAILED')
        if a.mode=='generation' and result not in (0,2,3):record('worker','WORKER_FAILED')
        if a.mode=='train' and result not in (0,2,130):record('worker','WORKER_FAILED')
        if a.mode=='train' and result!=0:dashboard(force=True,enabled=True,status='STOPPED' if result==130 else ('WAITING' if result==2 else 'FAILED'),phase='FINISHED')
        if a.mode in ('downloadrefs','registerrefs') and result not in (0,2,130):record('worker','WORKER_FAILED')
        summary.update(exit_code=result,status='REFERENCES_DOWNLOADED' if a.mode=='downloadrefs' and result==0 else 'REFERENCES_READY' if a.mode=='registerrefs' and result==0 else 'REFERENCES_INCOMPLETE_OR_CANCELLED' if a.mode=='registerrefs' and result==2 else 'DATA_ADDED' if a.mode=='adddata' and result==0 else 'TECHNICAL_TEST_COMPLETED' if a.mode=='test' and result==0 else ('TRAINING_DATA_REQUIRED' if a.mode=='train' and result==2 else ('TRAINED_NOT_QUALIFIED' if a.mode=='train' and result==0 else ('TRAINING_REQUIRED' if a.mode=='generation' and result==3 else ('DRAFT_NOT_RELEASED' if a.mode=='generation' and result==2 else ('CANDIDATE_NOT_RELEASED' if a.mode=='production' and result==2 else 'BLOCKED_OR_FAILED'))))))
        if a.mode=='test' and (out/'report.json').is_file():
            data=json.loads((out/'report.json').read_text(encoding='utf-8'))
            for k in ('vehicle','views','bytes_raw','iou_min','edge_ssim_min','inliers_min','dino','lpips','compression'):
                if k in data:summary[k]=data[k]
        if a.mode=='train' and result==130:summary['status']='STOPPED'
        print('Exit code:',result,flush=True)
        if a.mode=='test' and result==0 and any(summary.get(k,0)<t for k,t in [('iou_min',.98),('edge_ssim_min',.90),('inliers_min',.85)]):record('metrics','QUALITY_GATE_FAILED')
        return result
    except KeyboardInterrupt:
        if a.mode=='train':dashboard(force=True,enabled=True,status='STOPPED',phase='FINISHED')
        summary['status']='STOPPED';return 130
    except Exception as exc:
        if a.mode=='train':dashboard(force=True,enabled=True,status='FAILED',phase='FINISHED')
        record('worker',classify(exc));raise
    finally:
        awake.release()
        summary['duration_seconds']=round(time.monotonic()-started,2)
        (LOCAL/'latest.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
        lock.unlink(missing_ok=True)
        flush()
if __name__=='__main__':raise SystemExit(main())
