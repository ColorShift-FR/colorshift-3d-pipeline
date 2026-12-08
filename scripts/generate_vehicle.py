"""Local text-to-image -> image-to-mesh prototype. Generated geometry is NEVER approved for publication."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
from incidents import record,classify,flush
ROOT=Path(__file__).resolve().parents[1]
UPSTREAM='https://github.com/VAST-AI-Research/TripoSR.git'
COMMIT='107cefdc244c39106fa830359024f6a2f1c78871'
def save(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
def setup():
    """Install only on demand; reuse the already working PyTorch CUDA environment."""
    import importlib.util
    required=['diffusers','accelerate','omegaconf','einops','trimesh','rembg','onnxruntime','imageio']
    if any(importlib.util.find_spec(m) is None for m in required):
        subprocess.run([sys.executable,'-m','pip','install','-r',str(ROOT/'requirements-generation.txt')],check=True)
    target=ROOT/'local'/'engines'/('TripoSR-'+COMMIT[:12])
    if not (target/'.git').is_dir():
        target.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone','--no-checkout',UPSTREAM,str(target)],check=True)
        subprocess.run(['git','-C',str(target),'checkout','--detach',COMMIT],check=True)
    head=subprocess.check_output(['git','-C',str(target),'rev-parse','HEAD'],text=True).strip()
    if head!=COMMIT:raise RuntimeError('Unexpected TripoSR revision')
    if subprocess.check_output(['git','-C',str(target),'status','--porcelain','--untracked-files=no'],text=True).strip():raise RuntimeError('Modified TripoSR source')
    return target
def execute(stage,folder,args,env):
    print(stage,flush=True)
    log=folder/(stage+'.log')
    with log.open('w',encoding='utf-8') as f:
        proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/generation_worker.py'),*map(str,args)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
        for line in proc.stdout:
            print(line,end='',flush=True);f.write(line);f.flush()
        code=proc.wait()
    if code:
        record('photo' if stage=='IA_PHOTO' else 'worker',classify(log.read_text(encoding='utf-8',errors='replace')))
        raise subprocess.CalledProcessError(code,stage)
def main():
    p=argparse.ArgumentParser();p.add_argument('--vehicle',required=True);p.add_argument('--folder',required=True,type=Path);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    folder=a.folder.resolve()
    runs=folder/'generated';runs.mkdir(parents=True,exist_ok=True)
    out=runs/time.strftime('%Y%m%d-%H%M%S');out.mkdir(exist_ok=False)
    report={'vehicle_requested':a.vehicle,'status':'STARTED','release':'BLOCKED','identity_verified':False,'dimensions_verified':False,'wheel_pivots_verified':False,'materials_verified':False,'independent_views_verified':False,'source':'AI_GENERATED_NOT_AUTHENTIC','seed':a.seed}
    env={**os.environ,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1','HF_HOME':str(ROOT/'local'/'model-cache'),'U2NET_HOME':str(ROOT/'local'/'model-cache'/'u2net')}
    save(out/'report.json',report)
    try:
        print('Installation des moteurs IA si necessaire. Les poids seront telecharges au premier usage.',flush=True)
        engine=setup()
        execute('IA_PHOTO',out,['photo',a.vehicle,out,a.seed],env)
        report['status']='PHOTO_GENERATED';save(out/'report.json',report)
        execute('IA_3D',out,['mesh',engine,out],env)
        result=subprocess.run(['node',str(ROOT/'scripts/validate.cjs'),str(out/'draft.glb')],capture_output=True,text=True,encoding='utf-8',errors='replace')
        (out/'validator.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        if result.returncode:
            from incidents import validator_codes
            for code in validator_codes(result.stdout):record('validate',code)
            result.check_returncode()
        report.update(status='GENERATED_DRAFT',glb_bytes=(out/'draft.glb').stat().st_size)
        print('Brouillon IA genere. AUCUNE qualification de fidelite constructeur.',flush=True)
        print('Dossier : '+str(out),flush=True)
        if os.name=='nt':os.startfile(str(out))
        return 2
    except Exception as e:
        report['status']='GENERATION_FAILED';traceback.print_exc();record('worker',classify(e));return 1
    finally:
        save(out/'report.json',report);flush()
if __name__=='__main__':raise SystemExit(main())
