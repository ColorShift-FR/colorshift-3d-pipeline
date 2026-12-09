"""Prepare accepted local 3DRealCar scans, retaining real capture inputs and reviewed 3D targets."""
import json,os,subprocess
from pathlib import Path
from add_training_vehicle import DATA,prepare_vehicle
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
    print(f'{len(scans)} scans prets a etre examines. Ne jamais identifier un modele a partir du seul identifiant du scan.')
    author=input('Auteur / titulaire des droits du lot : ').strip()
    reviewer=input('Responsable du controle : ').strip()
    if not author or not reviewer:return 2
    if input('Droits du lot et des tiers verifies pour entrainement et usage commercial vise ? OUI : ').strip().upper()!='OUI':return 2
    proof=ask_file('Preuve locale des droits du lot',[('Preuves','*.pdf *.txt *.html *.png *.jpg'),('Tous','*.*')])
    if not proof:return 2
    proof=Path(proof)
    if not proof.is_file() or not proof.stat().st_size:return 2
    url='https://xiaobiaodu.github.io/3drealcar/download.html'
    for i,folder in enumerate(scans,1):
        verify_scope(root,folder)
        frames=[p for _,p in frames_in(folder)]
        print(f'\n{i}/{len(scans)} : {folder.name} | {len(frames)} photos')
        if os.name=='nt':os.startfile(str(folder))
        name=input('Identite exacte (marque, modele, generation, variante) ; vide = ignorer ; STOP = terminer : ').strip()
        if name.upper()=='STOP':break
        if not name:continue
        group=input('Groupe generation/famille commun aux variantes apparentees : ').strip()
        if not group:continue
        matches={r['split'] for r in data['samples'] if r['group'].casefold()==group.casefold() or r['name'].casefold()==name.casefold()}
        if len(matches)>1:raise ValueError('Existing identity/group leakage')
        if matches:split=next(iter(matches))
        else:
            counts={s:len({r['group'] for r in data['samples'] if r['split']==s}) for s in ('train','validation','test')}
            if not counts['train']:split='train'
            elif not counts['validation']:split='validation'
            elif not counts['test']:split='test'
            else:split=min(counts,key=lambda s:counts[s]/({'train':.8,'validation':.1,'test':.1}[s]))
        print('Repartition : '+split)
        meshes=[folder/n for n in ('export_refined.obj','textured_output.obj','texture_output.obj','export.obj') if (folder/n).is_file() and ordinary(folder/n)]
        for j,m in enumerate(meshes,1):print(f'{j}: {m.name}')
        choice=input('Numero du maillage isole et controle dans Blender ; vide = ignorer : ').strip()
        if not choice.isdigit() or not 1<=int(choice)<=len(meshes):continue
        source=meshes[int(choice)-1]
        axis=input('Direction avant APRES import OBJ standard dans Blender (Z haut) [+X/-X/+Y/-Y] : ').strip().upper()
        if axis not in ('+X','-X','+Y','-Y'):continue
        if input('Identite, maillage sans decor, textures, axes et photos correspondantes verifies ? OUI : ').strip().upper()!='OUI':continue
        prepare_vehicle(data,manifest,name,group,split,source,proof,author,url,reviewer,axis,frames,folder.name)
    build()
    print('Preparation terminee. Les sources 0-200 ne sont pas modifiees par cette commande.')
    return 0
if __name__=='__main__':raise SystemExit(main())
