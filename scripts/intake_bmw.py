"""Local guided import; source, evidence, geometry and mapping never leave the PC."""
import argparse,hashlib,json,os,shutil,subprocess,sys,webbrowser
from pathlib import Path
from license_gate import verify
from incidents import record,flush,classify
from vehicle_profile import digest as profile_digest
ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'source'
URL='https://sketchfab.com/3d-models/bmw-m3-competition-g80-0550ac4d2a3846b3bb75370eb8ef84c1'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
def ask_file(title,types):
    from tkinter import Tk,filedialog
    root=Tk();root.withdraw();root.attributes('-topmost',True)
    try:return filedialog.askopenfilename(title=title,filetypes=types)
    finally:root.destroy()
def run(source,mode):
    subprocess.run(['blender','--disable-autoexec','-b','--python-exit-code','1','-P',str(ROOT/'scripts/import_source.py'),'--',mode,str(source),str(FOLDER)],check=True)
def main():
    FOLDER.mkdir(exist_ok=True)
    profile=FOLDER/'profile.json'
    if not profile.exists():shutil.copyfile(ROOT/'profiles/bmw-m3-g80.json',profile)
    os.environ['CS_PROFILE']=str(profile.resolve())
    raw=FOLDER/'original.glb'; provenance=FOLDER/'provenance.json'; mapping=FOLDER/'mapping.json'
    if not raw.exists():
        expected=Path.home()/'Downloads'/'bmw_m3_competition_g80.glb'
        selected=None
        if expected.is_file():
            print('BMW detectee dans le dossier Downloads : '+expected.name)
            if input('Utiliser ce fichier telecharge officiellement depuis la page source ? [OUI/non] : ').strip().upper()=='OUI':
                selected=str(expected)
        if not selected:
            webbrowser.open(URL)
            print('Choisir le GLB officiel de la BMW G80. Ne pas utiliser un modele NC ou un rip.')
            selected=ask_file('Choisir le GLB BMW telecharge officiellement',[('GLB','*.glb')])
        if not selected:print('Source non acquise. Aucun test BMW lance.');return 2
        shutil.copyfile(selected,raw)
    if not provenance.exists():
        print('Verifier sur la page originale la version exacte de licence et les droits des marques/design/textures.')
        license_id=input('Licence exacte (CC-BY-4.0 / CC-BY-3.0 / CC0-1.0 / commercial-explicit) : ').strip()
        if license_id not in ('CC-BY-4.0','CC-BY-3.0','CC0-1.0','commercial-explicit'):return 2
        reviewer=input('Nom du responsable de la verification : ').strip()
        if not reviewer:return 2
        if input('Droits commerciaux, modification, redistribution web et droits tiers verifiés ? Taper OUI : ').strip()!='OUI':
            print('Droits non confirmes. Source locale conservee, production bloquee.');return 2
        proof=ask_file('Choisir la preuve locale de licence (page enregistree, PDF ou capture)',[('Evidence','*.pdf *.png *.jpg *.html *.txt'),('Tous','*.*')])
        if not proof:return 2
        p=FOLDER/('license-proof'+Path(proof).suffix.lower());shutil.copyfile(proof,p)
        data=dict(author='Sloftm_Carz (SLBofficial)',url=URL,license=license_id,sha256=digest(raw),proof=p.name,proof_sha256=digest(p),reviewer=reviewer,commercial_use=True,derivatives=True,web_distribution=True,third_party_rights_reviewed=True)
        save(provenance,data)
    data=verify(raw,provenance)
    if not mapping.exists():
        run(raw,'inspect')
        print('Inventaire cree : source/inventory.json et source/mapping.json. Ouvrir inspection.blend pour examiner le vehicule. Remplir mapping.json selon BMW.md puis relancer IMPORTER_BMW.bat.')
        if os.name=='nt':os.startfile(str(FOLDER))
        return 2
    if json.loads(mapping.read_text(encoding='utf-8-sig')).get('reviewed') is not True:
        print('Mapping non valide. Completer source/mapping.json selon BMW.md.');return 2
    if (FOLDER/'vehicle.blend').exists() or (FOLDER/'license.json').exists():
        print('Source de production deja presente. Aucun ecrasement.');return 2
    run(raw,'prepare')
    prepared=FOLDER/'prepared.blend';vehicle=FOLDER/'vehicle.blend'
    subprocess.run(['blender','--disable-autoexec','-b',str(prepared),'--python-exit-code','1','-P',str(ROOT/'scripts/prepare.py'),'--',str(vehicle)],check=True)
    final={**data,'original_file':raw.name,'original_sha256':digest(raw),'mapping_sha256':digest(mapping),'profile_sha256':profile_digest(profile),'sha256':digest(vehicle)}
    save(FOLDER/'license.json',final)
    verify(vehicle,FOLDER/'license.json')
    print('Source preparee. Lancer DEMARRER.bat pour produire des candidats. Publication toujours bloquee jusqu aux controles.')
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError,subprocess.SubprocessError) as e:
        record('prepare',classify(e));flush();raise
