"""Private local catalog: requested vehicle identity is separate from availability."""
import json,os,shutil,subprocess,sys,webbrowser
from pathlib import Path
from urllib.parse import urlencode
from vehicle_profile import load,slug,digest
from license_gate import verify
from source_discovery import discover
ROOT=Path(__file__).resolve().parents[1]
CATALOG=ROOT/'source'/'vehicles'
def folder_for(name,root=CATALOG):
    return root/slug(name)
def catalog_rows(root=CATALOG):
    rows=[]
    for p in sorted(root.glob('*/profile.json')):
        try:
            profile=load(p)
            rows.append((p.parent,profile))
        except (ValueError,OSError,TypeError):continue
    return rows
def ready(folder):
    try:
        p=folder/'profile.json'
        load(p);proof=verify(folder/'vehicle.blend',folder/'license.json')
        return proof.get('profile_sha256')==digest(p)
    except (ValueError,OSError,KeyError,TypeError):return False
def resolve(name,root=CATALOG):
    folder=folder_for(name,root)
    return folder if ready(folder) else None
def create_request(name,root=CATALOG):
    folder=folder_for(name,root);folder.mkdir(parents=True,exist_ok=True)
    file=folder/'request.json'
    if not file.exists():file.write_text(json.dumps({'name':name,'state':'SOURCE_REQUIRED'},indent=2,ensure_ascii=False),encoding='utf-8')
    return folder
def choose():
    print('Entrer la marque, le modele, la generation, annee et variante (ou vide pour quitter).')
    name=input('Vehicule : ').strip()
    if not name:return None
    folder=resolve(name)
    if folder:return folder
    # Backward compatibility: already imported G80 in original source folder.
    legacy=ROOT/'source'
    if (legacy/'profile.json').exists():
        try:
            if load(legacy/'profile.json')['name'].casefold()==name.casefold() and ready(legacy):return legacy
        except (ValueError,OSError,KeyError):pass
    folder=create_request(name)
    print('SOURCE_REQUIRED : aucune source preparee pour cette identite. Demande conservee localement.')
    # Only the vehicle identity is sent to the public provider; no files or results.
    discover(name,folder)
    print('Pour preparer la source : IMPORTER_VEHICULE.bat, meme nom exact.')
    return None
def command(folder):
    return [sys.executable,'-u','scripts/run.py','--stage','all','--source',str(folder/'vehicle.blend'),'--license',str(folder/'license.json'),'--profile',str(folder/'profile.json')]
