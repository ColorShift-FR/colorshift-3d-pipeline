"""Run both stages. Candidates are never automatically released."""
import argparse,csv,json,os,subprocess,sys,time,shutil
from pathlib import Path
from license_gate import verify
from reference_gate import seal,verify_reference
from incidents import record,classify,validator_codes
from vehicle_profile import load,digest
ROOT=Path(__file__).resolve().parents[1]
FIELDS=['iteration','parameter','bytes','iou_min','ssim_min','inliers_min','dino_min','lpips_max','accepted','status']
def dominates(a,b):
    return b is None or all(x>=y for x,y in zip(a,b)) and any(x>y for x,y in zip(a,b))
def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(); p.add_argument('--source',default='source/vehicle.blend'); p.add_argument('--license',default='source/license.json'); p.add_argument('--stage',choices=['photo','3d','all'],default='all'); p.add_argument('--profile',required=True,help='Vehicle dimensions and topology JSON'); p.add_argument('--reference',help='Accepted photo-stage directory, for --stage 3d'); args=p.parse_args()
    profile_path=Path(args.profile).resolve()
    profile=load(profile_path)
    os.environ['CS_PROFILE']=str(profile_path)
    deadline=time.monotonic()+10800
    work=ROOT/'experiments'/'runs'/time.strftime('%Y%m%d-%H%M%S'); work.mkdir(parents=True,exist_ok=False)
    print('Vehicle:',profile['name'],flush=True)
    print('Run directory:',work,flush=True)
    shutil.copyfile(profile_path,work/'vehicle-profile.json')
    command_count=0
    stage='startup'
    def incident(code):
        if os.environ.get('CS_LOCAL_INCIDENTS')=='1': record(stage,code)
    def log(row):
        f=work/'results.csv'; fresh=not f.exists() or not f.stat().st_size
        with f.open('a') as h:
            w=csv.DictWriter(h,fieldnames=FIELDS); w.writeheader() if fresh else None; w.writerow(row)
        with (work/'LOGBOOK.md').open('a') as h: h.write('\n- '+json.dumps(row,ensure_ascii=False)+'\n')
    def run(cmd,env=None):
        nonlocal command_count,stage
        lookup={'prepare.py':'prepare','render.py':'photo','export.py':'export','optimize.py':'optimize','check.py':'validate','validate.cjs':'validate','import_glb.py':'import','evaluate_set.py':'metrics'}
        for part in cmd:
            name=Path(str(part)).name
            if name in lookup: stage=lookup[name];break
        command_count+=1
        print(f'[{command_count}] '+str(cmd[0])+' '+str(cmd[1:4]),flush=True)
        remain=deadline-time.monotonic()
        if remain<=0: raise TimeoutError('3h budget exceeded')
        result=subprocess.run(list(map(str,cmd)),check=False,env=env,timeout=remain,capture_output=True,text=True,encoding='utf-8',errors='replace')
        (work/f'command-{command_count:03}.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        if result.returncode!=0:
            if any(Path(str(x)).name=='validate.cjs' for x in cmd):
                for code in validator_codes(result.stdout):incident(code)
            else:incident(classify(result.stdout+'\n'+result.stderr))
        result.check_returncode()
        return result
    def blender(source,script,dest,env=None):
        return run(['blender','--disable-autoexec','-b',source,'--python-exit-code','1','-P','scripts/'+script,'--',dest],env)
    def score(row,rows):
        row.update(iou_min=min(r['iou'] for r in rows),ssim_min=min(r['edge_ssim'] for r in rows),inliers_min=min(r['inliers'] for r in rows),dino_min=min(r['dino'] for r in rows),lpips_max=max(r['lpips'] for r in rows))
        return [row[k] for k in ('iou_min','ssim_min','inliers_min','dino_min')]+[-row['lpips_max']]
    def compare(ref,render,tag):
        # Run in a child process to enforce the global deadline, including model inference.
        result=run([sys.executable,'scripts/evaluate_set.py',ref,render])
        rows=json.loads(result.stdout); (work/f'{tag}.json').write_text(json.dumps(rows,indent=2)); return rows
    def failure(row,e):
        row['status']='BLOCKED: '+str(e)
        if isinstance(e,subprocess.CalledProcessError): (work/f'error-{row["iteration"]}.txt').write_text((e.stdout or '')+'\n'+(e.stderr or ''))
        if not isinstance(e,subprocess.CalledProcessError): incident(classify(e))
        log(row)
    try:
        stage='license'
        evidence=verify(args.source,args.license)
        if evidence.get('profile_sha256')!=digest(profile_path):raise ValueError('Source license manifest is not bound to selected vehicle profile')
        stage='startup'
        for exe in (('blender',) if args.stage=='photo' else ('blender','node')):
            if not shutil.which(exe): raise RuntimeError('Missing '+exe)
        if args.stage!='photo': run([sys.executable,'scripts/optimize.py','--check'])
        prepared=work/'neutral.blend'; blender(args.source,'prepare.py',prepared)
        if args.stage!='3d':
            anchor=work/'anchor'; blender(prepared,'render.py',anchor,{**os.environ,'CS_SAMPLES':'256','CS_RESOLUTION':'1024'})
            ref=None; best=None; stale=0
            for i,samples in enumerate([64,96,128,192,224,256]):
                if time.monotonic()>=deadline: break
                row=dict(iteration=f'photo-{i}',parameter=f'samples:{samples}',accepted=False); candidate=work/f'photo-{i}'
                try:
                    blender(prepared,'render.py',candidate,{**os.environ,'CS_SAMPLES':str(samples),'CS_RESOLUTION':'1024','CS_CAMERAS':str(anchor/'cameras.json')})
                    rows=compare(anchor,candidate,f'metrics-photo-{i}'); v=score(row,rows)
                    if all(r['pass'] for r in rows) and dominates(v,best):
                        seal(candidate,args.source,args.license,rows)
                        best=v; ref=candidate; row.update(accepted=True,status='PHOTO_CANDIDATE'); log(row); break
                    stale+=1; row['status']='REJECTED'; log(row)
                except Exception as e: stale+=1; failure(row,e)
            if ref is None:
                stage='photo';incident('QUALITY_GATE_FAILED')
                raise RuntimeError('No photo candidate met thresholds')
            shutil.copytree(ref,work/'reference'); ref=work/'reference'
        else:
            if not args.reference: raise ValueError('--reference is required')
            ref=Path(args.reference).resolve()
            stage='photo';verify_reference(ref,args.source,args.license)
        if args.stage=='photo':
            print('Photo candidate:',ref); return 0
    except Exception as e:
        failure(dict(iteration='setup',accepted=False),e); return 1
    best=None; stale=0
    for i,(ratio,level,codec) in enumerate([(1,'medium','meshopt'),(1,'high','meshopt'),(1,'high','draco'),(.9,'high','draco'),(.8,'high','draco'),(.7,'high','draco')]):
        if stale>=5 or time.monotonic()>=deadline: break
        row=dict(iteration=f'3d-{i}',parameter=f'decimate:{ratio};{codec}:{level}',accepted=False); raw=work/f'raw-{i}.glb'; candidate=work/f'candidate-{i}.glb'
        try:
            blender(prepared,'export.py',raw,{**os.environ,'CS_DECIMATE':str(ratio)})
            run([sys.executable,'scripts/optimize.py',raw,candidate,level,'--codec',codec]); row['bytes']=candidate.stat().st_size
            run([sys.executable,'scripts/check.py',candidate]); run(['node','scripts/validate.cjs',candidate])
            decoded=work/f'decoded-{i}.glb'
            run([sys.executable,'scripts/optimize.py',candidate,decoded,'--decode'])
            blender(prepared,'import_glb.py',decoded)
            render=work/f'render-{i}'; blender(decoded.with_suffix('.blend'),'render.py',render,{**os.environ,'CS_CAMERAS':str(ref/'cameras.json'),'CS_SAMPLES':'256','CS_RESOLUTION':'1024'})
            rows=compare(ref,render,f'metrics-3d-{i}'); v=score(row,rows)+[-row['bytes']]
            if all(r['pass'] for r in rows) and dominates(v,best):
                best=v; stale=0; row.update(accepted=True,status='CANDIDATE_ONLY'); shutil.copyfile(candidate,work/'best.glb'); log(row); break
            else: stale+=1; row['status']='REJECTED'; log(row)
        except Exception as e: stale+=1; failure(row,e)
    if best is None:
        stage='metrics';incident('NO_CANDIDATE');return 1
    print('No automatic release: logos, pivots, AO, dimensions of final GLB and real device benchmarks remain external gates.',flush=True)
    return 2
if __name__=='__main__': raise SystemExit(main())
