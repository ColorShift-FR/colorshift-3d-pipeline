"""Nonblocking supervision for CPU-only teacher processes."""
import os,subprocess,sys,time

class AuxWorker:
    def __init__(self,script,name,read_status,on_exit,complete=lambda:False,enabled=True):
        self.script=script;self.name=name;self.read_status=read_status;self.on_exit=on_exit
        self.complete=complete;self.enabled=enabled;self.proc=None;self.next_launch=0.;self.started=0.;self.last_notice=0.
    def __enter__(self):
        self.ensure();return self
    def ensure(self):
        if not self.enabled:return False
        now=time.monotonic()
        if self.proc is not None:
            code=self.proc.poll()
            if code is None:
                if now-self.last_notice>=120:
                    status=self.read_status()
                    print(f"{self.name} : {status.get('phase','INITIALISATION')} ; {status.get('cached',len(status.get('items',[])))} traite(s).",flush=True)
                    self.last_notice=now
                return True
            if self.proc.stdin:
                try:self.proc.stdin.close()
                except OSError:pass
            self.proc=None
            if self.complete():return False
            print(f'{self.name} : processus termine (code {code}). Nouvelle tentative differee.',flush=True)
            self.on_exit(code)
            self.next_launch=now+300
        if self.complete() or now<self.next_launch:return False
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','HF_HUB_DISABLE_TELEMETRY':'1','HF_HUB_ETAG_TIMEOUT':'10','HF_HUB_DOWNLOAD_TIMEOUT':'60'}
        env.setdefault('HF_HUB_DISABLE_XET','1')
        try:
            self.proc=subprocess.Popen([sys.executable,'-u',str(self.script)],stdin=subprocess.PIPE,env=env)
            self.started=self.last_notice=now
            print(f'{self.name} : processus CPU lance (PID {self.proc.pid}).',flush=True)
            return True
        except OSError:
            self.on_exit(-1);self.next_launch=now+300
            print(f'{self.name} : lancement impossible, apprentissage maintenu.',flush=True)
            return False
    def __exit__(self,*args):
        if self.proc is None:return
        try:self.proc.stdin.close()
        except OSError:pass
        try:self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:self.proc.terminate();self.proc.wait()
