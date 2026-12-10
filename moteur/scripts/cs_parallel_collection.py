"""Independent single-writer CPU collection. Parent pipe EOF requests shutdown."""
import argparse,json,os,subprocess,sys,threading,time
from pathlib import Path
from cs_reference_download import save

ROOT=Path(__file__).resolve().parents[1]
STATUS=ROOT/'local'/'v4-auto'/'parallel-collection.json'

def retry_delay(status,state):
    if status=='RATE_LIMITED':return max(600,int(state.get('retry_after',0)-time.time())+1)
    if status in ('OFFLINE','COLLECTION_ERROR'):return 600
    if status in ('EXHAUSTED','CACHE_FULL','DISK_LOW'):return 1800
    return 2

class Collector:
    def __init__(self,budget):
        self.budget=budget;self.proc=None;self.next_launch=0.
    def __enter__(self):
        self.ensure();return self
    def ensure(self):
        if self.proc is not None and self.proc.poll() is None:return True
        if time.monotonic()<self.next_launch:return False
        self.next_launch=time.monotonic()+60
        if self.proc is not None and self.proc.stdin:
            try:self.proc.stdin.close()
            except OSError:pass
        # Dedicated CPU budget: avoid contending with training for all cores.
        threads=str(max(1,min(4,(os.cpu_count() or 2)//4)))
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':threads,'MKL_NUM_THREADS':threads,'CS_COLLECT_CPU_THREADS':threads}
        try:
            self.proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--budget',str(self.budget)],stdin=subprocess.PIPE,env=env)
            return True
        except OSError:
            self.proc=None
            print('Collecteur CPU indisponible ; apprentissage local maintenu.',flush=True)
            return False
    def __exit__(self,*exc):
        if self.proc is not None:
            if self.proc.stdin:
                try:self.proc.stdin.close()
                except OSError:pass
            # Finish the in-flight request and atomic state write before the
            # training worker releases its lock or a Git update begins.
            self.proc.wait()

def acquire_writer_lock(path):
    """The OS releases this lock even when a previous process crashes."""
    path.parent.mkdir(parents=True,exist_ok=True)
    file=path.open('a+b')
    try:
        if os.name=='nt':
            import msvcrt
            file.seek(0,2)
            if file.tell()==0:file.write(b'0');file.flush()
            file.seek(0);msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        return file
    except OSError:
        file.close();return None

def run(budget):
    guard=acquire_writer_lock(STATUS.with_name('collector.lock'))
    if guard is None:
        print('Collecteur precedent encore actif ; nouvelle collecte reportee.',flush=True)
        return
    try:run_locked(budget)
    finally:guard.close()

def run_locked(budget):
    import torch
    from cs_random_references import collect_round,TrainingFilter,read_state
    torch.set_num_threads(int(os.environ.get('CS_COLLECT_CPU_THREADS','2')))
    torch.set_num_interop_threads(1)
    import cv2
    cv2.setNumThreads(1)
    stop=threading.Event()
    def monitor():
        try:sys.stdin.buffer.read(1)
        finally:stop.set()
    threading.Thread(target=monitor,daemon=True).start()
    token=os.environ.get('CS_WORKER_RUN_ID','')
    detector=None
    def factory():
        nonlocal detector
        if detector is None:detector=TrainingFilter(device='cpu')
        return detector
    def paused():
        try:
            d=json.loads((ROOT/'local'/'mobile'/'control.json').read_text(encoding='utf-8'))
            return d.get('pause_requested') is True
        except (OSError,ValueError,AttributeError):return False
    def publish(status,done=0,total=0,accepted=0,retry_at=0):
        save(STATUS,dict(status=status,done=done,total=total,accepted=accepted,retry_at=retry_at,updated=time.time(),run_id=token))
    def interrupted():return stop.is_set() or paused()
    try:
        retry_at=0;last='COLLECTING'
        while not stop.is_set():
            if paused():
                publish('PAUSED');stop.wait(2);continue
            if time.time()<retry_at:
                publish(last,retry_at=retry_at);stop.wait(min(5,max(0,retry_at-time.time())));continue
            try:
                publish('COLLECTING')
                status,_=collect_round(budget,max_seconds=90,progress=lambda d,t,a:publish('COLLECTING',d,t,a),detector_factory=factory,should_stop=interrupted)
            except (OSError,ValueError,RuntimeError) as exc:
                print('Collecte CPU reportee : '+type(exc).__name__,flush=True);status='COLLECTION_ERROR'
            if stop.is_set():break
            if paused():continue
            try:state=read_state()
            except (OSError,ValueError):state={}
            last=status;retry_at=time.time()+retry_delay(status,state)
            publish(status,retry_at=retry_at)
    finally:publish('STOPPED')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--budget',type=int,default=8);a=p.parse_args()
    if not 1<=a.budget<=12:raise ValueError('Invalid budget')
    run(a.budget)
