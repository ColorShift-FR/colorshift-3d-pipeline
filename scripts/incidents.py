"""Privacy-preserving incident queue. Never sends raw logs, assets, metrics or credentials."""
import argparse,hashlib,json,os,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO='ColorShift-FR/colorshift-3d-pipeline'
STAGES={'update','install','startup','gpu','license','prepare','photo','export','optimize','validate','import','metrics','worker','stop','diagnostic'}
CODES={'GIT_UNAVAILABLE','UPDATE_FAILED','UPDATE_DIVERGED','LOCAL_CHANGES','DEPENDENCY_FAILED','GPU_UNAVAILABLE','CUDA_OOM','DENOISER_UNAVAILABLE','NUMPY_MISSING','MODULE_MISSING','LICENSE_BLOCKED','DIMENSION_FAILED','QUALITY_GATE_FAILED','GLTF_INVALID','KTX_FAILED','TIMEOUT','COMMAND_FAILED','WORKER_FAILED','NO_CANDIDATE','REFERENCE_BLOCKED','UNKNOWN'}
def classify(message):
    s=str(message).lower()
    for code,patterns in (
        ('CUDA_OOM',('out of memory','cuda_error_out_of_memory')),
        ('DENOISER_UNAVAILABLE',('without openimagedenoiser','no device available to denoise')),
        ('NUMPY_MISSING',("no module named 'numpy'",)),
        ('MODULE_MISSING',('modulenotfounderror','no module named')),
        ('GPU_UNAVAILABLE',('no requested gpu','cuda indisponible','cuda unavailable','no compatible device')),
        ('DIMENSION_FAILED',('dimensions outside tolerance','ground or centering invalid')),
        ('LICENSE_BLOCKED',('source hash mismatch','rights not confirmed','missing license','missing evidence','unsupported license')),
        ('KTX_FAILED',('ktx','basisu','toktx')),
        ('TIMEOUT',('timed out','budget exceeded','timeoutexpired')),
    ):
        if any(p in s for p in patterns):return code
    return 'COMMAND_FAILED'
def revision():
    try:
        r=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,timeout=10)
        value=r.stdout.strip()
        if r.returncode==0 and re.fullmatch('[0-9a-f]{40}',value):return value
    except (OSError,subprocess.SubprocessError):pass
    return 'unknown'
def normalize(stage,code,rev):
    return {'stage':stage if stage in STAGES else 'worker','code':code if code in CODES else 'UNKNOWN','revision':rev if re.fullmatch('[0-9a-f]{40}',str(rev)) else 'unknown'}
def record(stage,code,root=ROOT,rev=None):
    data=normalize(stage,code,revision() if rev is None else rev)
    key=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:16]
    folder=Path(root)/'local'/'incidents';folder.mkdir(parents=True,exist_ok=True)
    file=folder/(key+'.json')
    if not file.exists():
        fd,temp=tempfile.mkstemp(dir=folder,suffix='.tmp')
        try:
            with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(data,f)
            os.replace(temp,file)
        finally:
            Path(temp).unlink(missing_ok=True)
    return file
def gh(args):
    return subprocess.run(['gh',*args,'--repo',REPO],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=30,env={**os.environ,'GH_PROMPT_DISABLED':'1'})
def flush(root=ROOT,send=gh):
    folder=Path(root)/'local'/'incidents'
    for file in sorted(folder.glob('*.json')):
        if file.with_suffix('.sent').exists():continue
        try:
            data=json.loads(file.read_text(encoding='utf-8-sig'))
            d=normalize(data.get('stage'),data.get('code'),data.get('revision'))
            key=hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:16]
            title=f"[ColorShift incident {key}] {d['stage']} / {d['code']}"
            # Search only titles; no local values except allowlisted fields and commit SHA.
            existing=send(['issue','list','--state','open','--search',key+' in:title','--limit','10','--json','title,url'])
            if existing.returncode!=0:continue
            match=next((x for x in json.loads(existing.stdout) if x.get('title')==title),None)
            if not match:
                body=f"Incident automatique ColorShift Windows.\n\n- Etape: {d['stage']}\n- Code: {d['code']}\n- Revision: {d['revision']}\n\nAucun resultat, fichier source, chemin local, jeton ni journal brut transmis. Examiner le code de cette revision et reproduire en CI. Les details restent sur le PC."
                result=send(['issue','create','--title',title,'--body',body])
                if result.returncode!=0:continue
            file.with_suffix('.sent').write_text('sent\n',encoding='utf-8')
        except (OSError,ValueError,TypeError,AttributeError,subprocess.SubprocessError):continue
    return sum(not p.with_suffix('.sent').exists() for p in folder.glob('*.json'))
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['flush','record']);p.add_argument('stage',nargs='?');p.add_argument('code',nargs='?');a=p.parse_args()
    if a.action=='record':record(a.stage,a.code)
    pending=flush()
    print(f'ColorShift incidents: {pending} pending locally.')
    return 0
if __name__=='__main__':raise SystemExit(main())
