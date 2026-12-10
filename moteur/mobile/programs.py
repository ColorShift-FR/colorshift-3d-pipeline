"""Authenticated mobile lifecycle operations. No arbitrary commands or force-kill."""
import json, os, re, secrets, subprocess, threading, time
from pathlib import Path

ACTIONS={'stop','update','start','restart','update_restart'}
STOP_TIMEOUT=7200
START_TIMEOUT=300

class ProgramError(Exception):pass

def read_dict(path):
    try:
        data=json.loads(path.read_text(encoding='utf-8-sig'))
        return data if isinstance(data,dict) else {}
    except (OSError,ValueError):return {}

def write_dict(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+secrets.token_hex(8)+'.tmp')
    try:
        temp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
        os.replace(temp,path)
    finally:temp.unlink(missing_ok=True)

class Programs:
    def __init__(self,repo,local,reload_server=None):
        self.repo=Path(repo);self.local=Path(local)
        self.lock=self.local/'worker.json'
        self.stop_file=self.local/'mobile'/'stop.json'
        self.pause_file=self.local/'mobile'/'control.json'
        self.log=self.local/'mobile'/'program.log'
        self.reload_server=reload_server
        self.mutex=threading.Lock()
        self.state_path=self.local/'mobile'/'program-state.json'
        old=read_dict(self.state_path)
        self.state={'busy':False,'action':None,'phase':'idle','message':'Aucune commande','updated':time.time()}
        if old.get('phase') in ('done','error'):self.state.update({k:old[k] for k in self.state if k in old})
        elif old.get('busy'):self.state.update(phase='error',message='Commande interrompue ; vérifier le traitement avant de recommencer.')
        self.reload_pending=False
        self.child=None;self.launch_id=None
    def worker(self):
        if not self.lock.exists():return None
        row=read_dict(self.lock)
        pid=row.get('pid')
        if type(pid) is not int or pid<=0:return {'mode':'unknown','pid':None}
        token=row.get('run_id','')
        return {'pid':pid,'mode':row.get('mode','unknown'),'run_id':token if isinstance(token,str) and re.fullmatch(r'[a-f0-9]{32}',token) else None}
    def status(self):
        with self.mutex:state=self.state.copy()
        worker=self.worker()
        state.update(worker_lock=worker is not None,worker_mode=worker['mode'] if worker else None,available=os.name=='nt')
        return state
    def set_state(self,**changes):
        with self.mutex:
            self.state.update(**changes,updated=time.time())
            write_dict(self.state_path,self.state)
    def submit(self,action):
        if not isinstance(action,str) or action not in ACTIONS:raise ValueError('Commande interdite')
        if os.name!='nt':raise ProgramError('Pilotage Windows uniquement')
        with self.mutex:
            if self.state['busy'] or self.reload_pending:raise ProgramError('Une commande est déjà en cours')
            self.state=dict(busy=True,action=action,phase='queued',message='Commande reçue',updated=time.time())
            write_dict(self.state_path,self.state)
            threading.Thread(target=self.run,args=(action,),daemon=True).start()
        return self.status()
    def stop(self):
        worker=self.worker()
        if worker is None:return
        if worker['mode']!='train' or not worker['pid']:
            raise ProgramError('Traitement non identifié ou autre que l’apprentissage : arrêt local requis.')
        if not worker.get('run_id'):raise ProgramError('Ancien worker : installer cette version et relancer une fois depuis le PC.')
        self.set_state(phase='stopping',message='Arrêt demandé à la prochaine sauvegarde')
        write_dict(self.stop_file,{'pid':worker['pid'],'run_id':worker['run_id'],'requested':time.time()})
        deadline=time.monotonic()+STOP_TIMEOUT
        while True:
            current=self.worker()
            if current is None:break
            if current!=worker:raise ProgramError('Le traitement a changé : opération interrompue.')
            if time.monotonic()>=deadline:
                raise ProgramError('Arrêt non confirmé ; aucune mise à jour effectuée. Vérifier le PC.')
            time.sleep(2)
        self.stop_file.unlink(missing_ok=True)
    def require_idle(self):
        if self.lock.exists():raise ProgramError('Traitement actif ou verrou persistant : arrêt requis.')
        if self.child is not None and self.child.poll() is None:
            raise ProgramError('Le programme précédent termine encore son exécution.')
    def command(self,action):
        if action not in ('update','train'):raise ValueError('Commande interdite')
        # Absolute PowerShell executable; paths and arguments fixed in code.
        system=Path(os.environ.get('SystemRoot',r'C:\Windows'))
        exe=system/'System32'/'WindowsPowerShell'/'v1.0'/'powershell.exe'
        script=self.repo/'moteur'/'scripts'/('bootstrap.ps1' if action=='update' else 'windows.ps1')
        return [str(exe),'-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-File',str(script),'-Action',action]
    def spawn(self,action):
        self.log.parent.mkdir(parents=True,exist_ok=True)
        env={**os.environ,'CS_MOBILE_NONINTERACTIVE':'1','GIT_TERMINAL_PROMPT':'0','GCM_INTERACTIVE':'Never','GH_PROMPT_DISABLED':'1','PYTHONUTF8':'1'}
        # The worker must not inherit mobile authentication secrets.
        for key in ('CS_MOBILE_PASSWORD','CS_MOBILE_SESSION','CS_MOBILE_LAUNCH_ID','CS_NESTED_INSTALL'):env.pop(key,None)
        if action=='train':env['CS_MOBILE_LAUNCH_ID']=self.launch_id
        with self.log.open('ab') as out:
            out.write(('\n--- '+action+' '+time.strftime('%Y-%m-%d %H:%M:%S')+' ---\n').encode())
            return subprocess.Popen(self.command(action),cwd=self.repo,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    def update(self):
        self.require_idle()
        self.set_state(phase='updating',message='Synchronisation GitHub (main, fast-forward uniquement)')
        proc=self.spawn('update')
        # Never kill git mid-merge. Keep the command busy until it exits.
        code=proc.wait()
        if code!=0:raise ProgramError(f'Mise à jour refusée ou échouée (code {code}). Voir le journal local.')
    def start(self):
        self.require_idle()
        self.set_state(phase='starting',message='Démarrage de l’apprentissage')
        self.stop_file.unlink(missing_ok=True)
        write_dict(self.pause_file,{'pause_requested':False,'updated':time.time()})
        self.launch_id=secrets.token_hex(16)
        self.child=self.spawn('train')
        deadline=time.monotonic()+START_TIMEOUT
        while True:
            code=self.child.poll()
            if code is not None:raise ProgramError(f'Démarrage interrompu (code {code}). Voir le journal local.')
            worker=self.worker()
            if worker and worker['mode']=='train' and worker['pid'] and worker.get('run_id')==self.launch_id:return
            if worker and worker['mode']!='unknown':raise ProgramError('Un autre traitement a pris le verrou.')
            if time.monotonic()>=deadline:
                raise ProgramError('Démarrage non confirmé ; vérifier le journal local. Aucun second démarrage automatique.')
            time.sleep(1)
    def wait_child_exit(self):
        if self.child is not None:
            try:self.child.wait(timeout=60)
            except subprocess.TimeoutExpired:raise ProgramError('Le programme précédent termine encore son exécution.')
        # A manually launched PowerShell wrapper can still be flushing incidents
        # after its worker lock is removed. Wait for its exclusive OS file handle.
        guard=self.local/'operation.lock'
        deadline=time.monotonic()+60
        while guard.exists():
            try:
                with guard.open('rb'):pass
                break
            except PermissionError:
                if time.monotonic()>=deadline:raise ProgramError('Le programme Windows termine encore son exécution.')
                time.sleep(2)
    def run(self,action):
        updated=False
        try:
            if action in ('stop','restart','update_restart'):
                self.stop();self.wait_child_exit()
            if action in ('update','update_restart'):
                self.update();updated=True
            if action in ('start','restart','update_restart'):self.start()
            messages={'stop':'Apprentissage arrêté','update':'Mise à jour terminée','start':'Apprentissage lancé (verrou confirmé)','restart':'Apprentissage relancé','update_restart':'Mise à jour terminée et apprentissage relancé'}
            if updated and self.reload_server:
                with self.mutex:self.reload_pending=True
            self.set_state(busy=False,phase='done',message=messages[action])
        except (ProgramError,OSError,subprocess.SubprocessError) as exc:
            if updated and self.reload_server:
                with self.mutex:self.reload_pending=True
            self.set_state(busy=False,phase='error',message=str(exc) if isinstance(exc,ProgramError) else 'Échec local : consulter le journal sur le PC.')
        finally:
            # Reloading the mobile server is a separate local operation.
            if updated and self.reload_server:
                with self.mutex:self.reload_pending=True
                self.reload_server()
