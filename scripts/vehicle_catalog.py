"""Private local catalog: requested vehicle identity is separate from availability."""
import json,os,shutil,subprocess,sys,webbrowser
from pathlib import Path
from urllib.parse import urlencode
from vehicle_profile import load,slug,digest
from license_gate import verify
from source_discovery import discover
import cs_vehiclesdb as vdb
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
    folder=create_request(name)
    if vdb.configured():
        try:
            request=folder/'request.json'
            cached=json.loads(request.read_text(encoding='utf-8')).get('vehiclesdb')
            if cached:
                vdb.validated_id(cached['id'])
                print('Modele enregistre : '+cached['id'])
                print(vdb.CREDIT+' — '+vdb.CREDIT_URL)
            else:
                print('Resolution VehiclesDB : 1 credit par demande.')
                data=vdb.resolve(name)
                ident=vdb.choose_match(data)
                if not ident:return None
                vdb.save_request(request,vdb.identity_record(ident,data))
        except vdb.ResolverError as exc:
            print('Resolution interrompue : '+exc.code,flush=True)
            if exc.status==402:print('Credits VehiclesDB epuises. Aucun achat automatique.')
            return None
    else:
        print('VehiclesDB non configure : identification locale uniquement.')
    print('Generation V3 : recherche de references exactes, 20 vues puis reconstruction locale. Une ou deux photos peuvent etre necessaires.')
    return folder
def command(folder):
    return [sys.executable,'-u','scripts/run.py','--stage','all','--source',str(folder/'vehicle.blend'),'--license',str(folder/'license.json'),'--profile',str(folder/'profile.json')]
