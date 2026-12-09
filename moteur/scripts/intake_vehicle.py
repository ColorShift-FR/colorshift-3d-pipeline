"""Import any wheeled vehicle from a licensed local GLB using a reviewed profile."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
from intake_bmw import ask_file
from vehicle_profile import load,digest,ROLES
from vehicle_catalog import create_request,ROOT
from license_gate import verify
from incidents import record,flush,classify
def save(p,data):p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    name=input('Marque / modele / generation / annee / variante : ').strip()
    if not name:return 2
    folder=create_request(name);profile=folder/'profile.json'
    if not profile.exists():
        print('Profil dimensionnel : fournir un JSON existant ou saisir des valeurs documentees.')
        if input('Creer le profil ici ? [OUI/non] : ').strip().upper()=='OUI':
            source=input('Source fiable des dimensions (URL ou reference du document) : ').strip()
            dims={}
            for key,label in [('length','Longueur'),('width','Largeur hors retroviseurs'),('height','Hauteur'),('wheelbase','Empattement premier/dernier essieu')]:
                dims[key]=float(input(label+' en metres : ').strip().replace(',','.'))
            layout=input('Essieux (ex. FL FR;RL RR ou F;R) [FL FR;RL RR] : ').strip() or 'FL FR;RL RR'
            axles=[x.split() for x in layout.upper().split(';')]
            roles=input('Roles materiaux presents, separes par des espaces [8 roles standard] : ').strip().split() or list(ROLES)
            draft=folder/'profile-draft.json'
            save(draft,dict(schema=1,name=name,dimension_source=source,dimensions_m=dims,wheels=[w for a in axles for w in a],axles=axles,materials=roles))
            load(draft);draft.replace(profile)
        else:
            src=ask_file('Profil du vehicule',[('JSON','*.json')])
            if not src:return 2
            data=load(src)
            if data['name'].casefold()!=name.casefold():raise ValueError('Profile identity mismatch')
            shutil.copyfile(src,profile)
    data=load(profile)
    if data['name'].casefold()!=name.casefold():raise ValueError('Profile identity mismatch')
    os.environ['CS_PROFILE']=str(profile.resolve())
    raw=folder/'original.glb';manifest=folder/'provenance.json';mapping=folder/'mapping.json'
    if not raw.exists():
        path=ask_file('Choisir le GLB acquis legalement',[('GLB','*.glb')])
        if not path:return 2
        shutil.copyfile(path,raw)
    if not manifest.exists():
        author=input('Auteur : ').strip();url=input('URL de la source officielle : ').strip()
        license_id=input('Licence exacte (CC-BY-4.0 / CC-BY-3.0 / CC0-1.0 / commercial-explicit) : ').strip()
        reviewer=input('Responsable de la verification : ').strip()
        if not author or not url or not reviewer or license_id not in ('CC-BY-4.0','CC-BY-3.0','CC0-1.0','commercial-explicit'):return 2
        if input('Droits commerciaux, modification, redistribution web et droits tiers verifiés ? Taper OUI : ').strip()!='OUI':return 2
        proof=ask_file('Preuve locale de licence',[('Evidence','*.pdf *.png *.jpg *.html *.txt'),('Tous','*.*')])
        if not proof:return 2
        p=folder/('license-proof'+Path(proof).suffix.lower());shutil.copyfile(proof,p)
        save(manifest,dict(author=author,url=url,license=license_id,sha256=digest(raw),proof=p.name,proof_sha256=digest(p),reviewer=reviewer,commercial_use=True,derivatives=True,web_distribution=True,third_party_rights_reviewed=True))
    evidence=verify(raw,manifest)
    def run(mode):
        subprocess.run(['blender','--disable-autoexec','-b','--python-exit-code','1','-P',str(ROOT/'scripts/import_source.py'),'--',mode,str(raw),str(folder)],check=True)
    if not mapping.exists():
        run('inspect')
        print('Inventaire local cree. Completer mapping.json selon VEHICULES.md puis relancer avec le meme nom.')
        if os.name=='nt':os.startfile(str(folder))
        return 2
    if json.loads(mapping.read_text(encoding='utf-8-sig')).get('reviewed') is not True:print('Mapping a valider.');return 2
    final=folder/'vehicle.blend';lic=folder/'license.json'
    if final.exists() or lic.exists():print('Source de production deja presente. Aucun ecrasement.');return 2
    run('prepare')
    subprocess.run(['blender','--disable-autoexec','-b',str(folder/'prepared.blend'),'--python-exit-code','1','-P',str(ROOT/'scripts/prepare.py'),'--',str(final)],check=True)
    save(lic,{**evidence,'original_file':raw.name,'original_sha256':digest(raw),'mapping_sha256':digest(mapping),'profile_sha256':digest(profile),'sha256':digest(final)})
    verify(final,lic)
    print('Source prete pour le moteur de production. Publication non autorisee automatiquement.')
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError,subprocess.SubprocessError) as e:
        record('prepare',classify(e));flush();raise
