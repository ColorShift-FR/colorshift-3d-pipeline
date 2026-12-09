"""Prepare accepted local 3DRealCar scans, retaining real capture inputs and reviewed 3D targets."""
import json,os,subprocess,shutil
from collections import Counter
from pathlib import Path
from add_training_vehicle import DATA,prepare_vehicle,PreparationFailure
from cs_3drealcar_cleanup import scan_folders,frames_in,verify_scope,ordinary,MAX_KEEP,MIN_AUTO_KEEP
from intake_bmw import ask_file
from cs_v3_catalog import build
from cs_3drealcar_inventory import OUT
ROOT=Path(__file__).resolve().parents[1]
def main():
    root=Path.home()/'Downloads'/'0-200'
    if not root.is_dir() or not ordinary(root):print('Dossier 0-200 absent');return 2
    DATA.mkdir(parents=True,exist_ok=True)
    manifest=DATA/'dataset.json'
    data=json.loads(manifest.read_text(encoding='utf-8-sig')) if manifest.exists() else {'schema':1,'origin':'COLORSHIFT_REVIEWED_REAL','samples':[]}
    if data.get('origin')!='COLORSHIFT_REVIEWED_REAL' or data.get('schema')!=1:raise ValueError('Corpus incompatible')
    report=OUT/'nettoyage-bilan.json'
    if not report.is_file():print('Nettoyage a effectuer en premier.');return 2
    clean={r['scan'] for r in json.loads(report.read_text(encoding='utf-8')).get('scans',[]) if r.get('status')=='CLEANED' and not r.get('errors')}
    existing={r.get('scan_id') for r in data['samples']}
    scans=[f for f in scan_folders(root) if f.name in clean and f.name not in existing and MIN_AUTO_KEEP<=len(frames_in(f))<=MAX_KEEP]
    if not scans:print('Aucun nouveau scan nettoye admissible.');return 2
    print(f'{len(scans)} scans a preparer automatiquement, sans nom commercial.')
    author=input('Auteur / titulaire des droits du lot : ').strip()
    reviewer=input('Responsable du controle : ').strip()
    if not author or not reviewer:return 2
    if input('Droits du lot et des tiers verifies pour entrainement et usage commercial vise ? OUI : ').strip().upper()!='OUI':return 2
    proof=ask_file('Preuve locale des droits du lot',[('Preuves','*.pdf *.txt *.html *.png *.jpg'),('Tous','*.*')])
    if not proof:return 2
    proof=Path(proof)
    if not proof.is_file() or not proof.stat().st_size:return 2
    url='https://xiaobiaodu.github.io/3drealcar/download.html'
    results=[]
    prepared=0
    consecutive_geometry=0
    aborted=False
    for i,folder in enumerate(scans,1):
        verify_scope(root,folder)
        frames=[p for _,p in frames_in(folder)]
        print(f'\n{i}/{len(scans)} : {folder.name} | {len(frames)} photos')
        name='3DRealCar scan '+folder.name
        group='anonymous-scan-'+folder.name
        counts={s:len({r['group'] for r in data['samples'] if r['split']==s}) for s in ('train','validation','test')}
        if not counts['train']:split='train'
        elif not counts['validation']:split='validation'
        elif not counts['test']:split='test'
        else:split=min(counts,key=lambda s:counts[s]/({'train':.8,'validation':.1,'test':.1}[s]))
        print('Repartition : '+split)
        meshes=[folder/n for n in ('textured_output.obj','texture_output.obj','export_refined.obj','export.obj') if (folder/n).is_file() and ordinary(folder/n)]
        if shutil.disk_usage(DATA).free<5*1024**3:
            print('Espace disque insuffisant : arret propre, exemples deja prepares conserves.',flush=True)
            break
        # Prefer refined textured geometry; other meshes are tried only if present.
        if not meshes:continue
        try:
            # Try alternate scanner meshes only after a known geometry rejection.
            # A technical/render error is never hidden by switching inputs.
            for j,mesh in enumerate(meshes):
                try:
                    print('Maillage candidat : '+mesh.name,flush=True)
                    prepare_vehicle(data,manifest,name,group,split,mesh,proof,author,url,reviewer,'AUTO',frames,folder.name,anonymous=True)
                    break
                except PreparationFailure as exc:
                    if not exc.geometry_rejection or j==len(meshes)-1:raise
                    print('Candidat geometrique rejete : '+exc.signature,flush=True)
                    print('Essai du maillage alternatif.',flush=True)
            prepared+=1
            consecutive_geometry=0
            results.append({'scan':folder.name,'status':'PREPARED_PROVISIONAL','split':split})
        except PreparationFailure as exc:
            print(str(exc),flush=True)
            print(exc.details,flush=True)
            results.append({'scan':folder.name,'status':'SKIPPED_PREPARATION','error':type(exc).__name__,'stage':exc.stage,'geometry_rejection':exc.geometry_rejection})
            consecutive_geometry+=1
            if not exc.geometry_rejection or consecutive_geometry>=3:
                aborted=True
                print('Arret de protection : erreur de Blender ou trois rejets geometriques consecutifs. Corriger la cause avant de reprendre.',flush=True)
        except (ValueError,subprocess.CalledProcessError,OSError) as exc:
            print('Scan non prepare : '+str(exc),flush=True)
            results.append({'scan':folder.name,'status':'SKIPPED_PREPARATION','error':type(exc).__name__})
            consecutive_geometry+=1
            if isinstance(exc,(OSError,subprocess.CalledProcessError)) or consecutive_geometry>=3:
                aborted=True
        from cs_3drealcar_inventory import save
        save(OUT/'preparation-bilan.json',{'scans':results})
        print(f'Progression : {i}/{len(scans)} ; {prepared} prepares',flush=True)
        if aborted:break
    build()
    print('Preparation terminee. Les sources 0-200 ne sont pas modifiees par cette commande.')
    return 2 if aborted or not prepared else 0
if __name__=='__main__':raise SystemExit(main())
