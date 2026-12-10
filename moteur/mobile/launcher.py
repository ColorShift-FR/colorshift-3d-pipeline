"""Local console supervisor: restart server on its explicit reload exit only."""
import os,secrets,subprocess,sys
from pathlib import Path

def main():
    server=Path(__file__).resolve().with_name('server.py')
    env={**os.environ,'CS_MOBILE_SUPERVISED':'1','CS_MOBILE_PASSWORD':secrets.token_urlsafe(18),'PYTHONUTF8':'1'}
    try:
        while True:
            result=subprocess.call([sys.executable,'-u',str(server)],env=env)
            if result!=75:return result
            print('ColorShift Mobile : rechargement de la version mise a jour. Code de connexion inchange.',flush=True)
    except KeyboardInterrupt:return 130

if __name__=='__main__':raise SystemExit(main())
