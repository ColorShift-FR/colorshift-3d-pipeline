"""Local reviewed real training sample ingestion; no automatic download or legal approval."""
import json,os,shutil,subprocess,sys,uuid
from pathlib import Path
from cs_models import VIEWS
from cs_dataset import digest
from incidents import record,flush,classify
from cs_prepare_diagnostics import error_signature,known_geometry_failure,tail
from intake_bmw import ask_file
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'source/training'
class PreparationFailure(RuntimeError):
    def __init__(self,stage,log,returncode):
        self.stage=stage;self.log=log;self.returncode=returncode
        self.details=tail(log,40)
        self.signature=error_signature(self.details)
        self.geometry_rejection=stage=='volume' and known_geometry_failure(self.signature)
        super().__init__(f'{stage}: {self.signature} (code {returncode})')

def main():
    DATA.mkdir(parents=True,exist_ok=True)
    name=input('Identite exacte du vehicule (marque, modele, annee, variante) : ').strip()
    if not name:return 2
    group=input('Groupe generation/famille (identique pour toutes variantes apparentees) : ').strip()
    if not group:return 2
    manifest=DATA/'dataset.json'
    data=json.loads(manifest.read_text(encoding='utf-8-sig')) if manifest.exists() else {'schema':1,'origin':'COLORSHIFT_REVIEWED_REAL','samples':[]}
    if data.get('origin')!='COLORSHIFT_REVIEWED_REAL' or data.get('schema')!=1:raise ValueError('Existing manifest not a managed real dataset')
    matches={r['split'] for r in data['samples'] if r['group'].casefold()==group.casefold() or r['name'].casefold()==name.casefold()}
    if len(matches)>1:raise ValueError('Existing identity/group leakage')
    split=next(iter(matches)) if matches else input('Repartition du groupe [train/validation/test] : ').strip().lower()
    if split not in ('train','validation','test'):return 2
    print('Groupe dans : '+split)
    source=ask_file('Choisir un GLB ou OBJ acquis legalement pour apprentissage',[('Modeles 3D','*.glb *.obj'),('GLB','*.glb'),('OBJ','*.obj')])
    if not source:return 2
    source=Path(source).resolve()
    if source.suffix.lower() not in ('.glb','.obj'):return 2
    if source.suffix.lower()=='.obj':
        print('OBJ : verifier dans Blender le vehicule isole, sans sol ni decor, le haut Z et la direction avant apres import OBJ standard.')
        if input('Geometrie et axes controles, textures presentes ? OUI : ').strip().upper()!='OUI':return 2
    author=input('Auteur / titulaire des droits : ').strip();url=input('Source officielle / reference : ').strip()
    reviewer=input('Responsable de verification : ').strip()
    if not author or not url or not reviewer:return 2
    if input('Droits d entrainement et usage commercial vise effectivement verifies (y compris droits tiers) ? OUI : ').strip()!='OUI':
        print('Droits non confirmes, exemple refuse.');return 2
    proof=ask_file('Preuve locale des droits d entrainement et usage',[('Evidence','*.pdf *.png *.jpg *.html *.txt'),('Tous','*.*')])
    if not proof:return 2
    axis=input('Direction avant APRES import Blender (Z haut) [+X/-X/+Y/-Y] : ').strip().upper()
    if axis not in ('+X','-X','+Y','-Y'):return 2
    return prepare_vehicle(data,manifest,name,group,split,source,proof,author,url,reviewer,axis)
def prepare_vehicle(data,manifest,name,group,split,source,proof,author,url,reviewer,axis,capture_paths=(),scan_id=None,anonymous=False):
    if shutil.disk_usage(DATA).free<5*1024**3:raise ValueError('Insufficient disk space for training preparation')
    ident='real-'+uuid.uuid4().hex[:12];folder=DATA/ident;folder.mkdir()
    # OBJ keeps its original location to resolve MTL and textures. Never copy the whole scan.
    if source.suffix.lower()=='.obj':raw=source
    else:
        raw=folder/'original.glb';shutil.copyfile(source,raw)
    evidence=folder/('rights'+Path(proof).suffix.lower());shutil.copyfile(proof,evidence)
    if not evidence.stat().st_size:raise ValueError('Empty rights evidence')
    print('Preparation du volume et des 24 images...',flush=True)
    def run(label,cmd,env=None):
        with (folder/(label+'.log')).open('w',encoding='utf-8') as f:
            p=subprocess.run(list(map(str,cmd)),env=env,stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:
            if anonymous:raise PreparationFailure(label,folder/(label+'.log'),p.returncode)
            record('prepare' if label=='volume' else 'photo',classify((folder/(label+'.log')).read_text(encoding='utf-8',errors='replace')));p.check_returncode()
    run('volume',['blender','--disable-autoexec','-b','--python-exit-code','1','-P',ROOT/'scripts/cs_voxelize.py','--',raw,folder,axis])
    if anonymous:
        audit=json.loads((folder/'geometry-audit.json').read_text(encoding='utf-8'))
        print('Geometrie extraite : '+json.dumps(audit.get('foreground_audit',{})),flush=True)
    env={**os.environ,'CS_CAMERAS':str(folder/'fixed-cameras.json'),'CS_RESOLUTION':'128','CS_SAMPLES':'64'}
    run('render',['blender','--disable-autoexec','-b',folder/'normalized.blend','--python-exit-code','1','-P',ROOT/'scripts/render.py','--',folder/'views'],env)
    from PIL import Image
    imgs=[]
    for i in range(24):
        p=folder/'views'/f'{i:02d}.png'
        with Image.open(p) as im:
            if im.mode!='RGBA' or im.size!=(128,128) or im.getchannel('A').getextrema()[1]==0:raise ValueError('Invalid training render')
        imgs.append(p.relative_to(DATA).as_posix())
    refs=[]
    if capture_paths:
        from PIL import Image,ImageOps
        refdir=folder/'captures';refdir.mkdir()
        for i,p in enumerate(capture_paths):
            target=refdir/f'{i:02d}.png'
            with Image.open(p) as im:
                im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((512,512),Image.Resampling.LANCZOS);im.save(target)
            refs.append(target.relative_to(DATA).as_posix())
    if anonymous:
        import numpy as np
        vox=np.load(folder/'occupancy.npy',allow_pickle=False)
        if not .008<=float(vox.mean())<=.40:raise ValueError('Occupancy outside preliminary vehicle bounds')
        for p in (folder/'views').glob('*.png'):
            with Image.open(p) as im:
                mask=np.asarray(im.getchannel('A'))>127
                if not .025<=float(mask.mean())<=.85 or mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():raise ValueError('Invalid preliminary silhouette')
    row=dict(id=ident,name=name,group=group,split=split,kind='reviewed_real',training_rights_reviewed=True,author=author,source_url=url,reviewer=reviewer,source_sha256=digest(raw),license_proof=evidence.relative_to(DATA).as_posix(),license_sha256=digest(evidence),views=[list(v) for v in VIEWS],images=imgs,occupancy=f'{ident}/occupancy.npy')
    if refs:row['reference_images']=refs
    if scan_id:row['scan_id']=scan_id
    if anonymous:row.update(kind='anonymous_scan',identity_verified=False,heading_verified=False,geometry_review='AUTOMATIC_PRELIMINARY')
    data['samples'].append(row)
    tmp=manifest.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(manifest)
    print('Exemple ajoute. Groupes:',{s:len({r['group'] for r in data['samples'] if r['split']==s}) for s in ('train','validation','test')},flush=True)
    print('Un petit corpus ne suffit pas a apprendre tous les vehicules.',flush=True)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:
        record('prepare',classify(e));flush();raise
