"""V16 throughput controls. One optimizer writer, bounded CPU queue."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc,os,time
import torch

def env_int(name,default,low,high):
    try:return max(low,min(high,int(os.environ.get(name,str(default)))))
    except ValueError:return default

class Prefetch:
    def __init__(self,items,load,workers=2,depth=4):
        self.items=iter(items);self.load=load
        self.workers=max(1,workers);self.depth=max(1,depth)
        self.queue=deque()
    def __enter__(self):
        self.pool=ThreadPoolExecutor(max_workers=self.workers,thread_name_prefix='cs-turbo-read')
        self.fill();return self
    def fill(self):
        while len(self.queue)<self.depth:
            try:item=next(self.items)
            except StopIteration:break
            self.queue.append(self.pool.submit(self.load,item))
    def take(self,n=1):
        if not 1<=n<=len(self.queue):raise ValueError('Invalid prefetch count')
        results=[self.queue.popleft().result() for _ in range(n)]
        self.fill();return results
    def __exit__(self,*args):
        self.pool.shutdown(wait=True,cancel_futures=True)

class AdaptiveBatch:
    def __init__(self,device,max_batch=8,start=2):
        self.device=torch.device(device);self.cuda=self.device.type=='cuda'
        self.cap=max(1,max_batch) if self.cuda else 1
        self.size=min(self.cap,max(1,start))
        self.oom_retries=0;self.updates=0;self.examples=0
        self.max_used=0;self.peak_bytes=0;self.successes=0
    def limit(self):
        if self.cuda and self.size>1:
            free,total=torch.cuda.mem_get_info(self.device)
            # Other processes may occupy VRAM. Leave room for activations.
            if free<min(768*1024**2,total*.10):return 1
        return self.size
    def run(self,items,optimizer,backward,parameters):
        """backward(items) computes mean gradients, never updates weights.
        Retry only allocation errors before optimizer.step. Do not retry a
        partially executed optimizer step: it could already have changed weights.
        """
        items=list(items)
        if not items:raise ValueError('Empty training batch')
        params=list(parameters)
        results=[]
        while items:
            n=min(len(items),self.limit());part=items[:n]
            optimizer.zero_grad(set_to_none=True)
            oom=False
            try:
                if self.cuda:torch.cuda.reset_peak_memory_stats(self.device)
                out=backward(part)
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            except torch.cuda.OutOfMemoryError:
                if not self.cuda or n==1:raise
                oom=True
            if oom:
                optimizer.zero_grad(set_to_none=True)
                gc.collect();torch.cuda.empty_cache()
                self.size=max(1,n//2);self.successes=0;self.oom_retries+=1
                print(f'Turbo : lot {n} trop grand, reprise avec {self.size}.',flush=True)
                continue
            optimizer.step()
            self.updates+=1;self.examples+=n;self.max_used=max(self.max_used,n)
            results.extend(out);items=items[n:]
            if self.cuda:
                peak=torch.cuda.max_memory_allocated(self.device)
                self.peak_bytes=max(self.peak_bytes,peak)
                free,total=torch.cuda.mem_get_info(self.device)
                if n==self.size and peak<total*.60 and free>total*.20:
                    self.successes+=1
                    if self.successes>=4:
                        self.size=min(self.cap,self.size*2);self.successes=0
                else:self.successes=0
        return results

def observed_batch_key(ex):
    from cs_angle_labels import training_label,valid_index
    if valid_index(training_label(ex[1])):return None
    # Unknown-pose observed task only; high-res and low-res bases are separate.
    return 512 if ex[1].get('weak_mask_quality',{}).get('target_resolution',256)>=512 else 256

def order_real_blocks(schedule,count,block=4):
    if not schedule:return []
    out=[]
    for start in range(0,count,block):
        part=[schedule[i%len(schedule)] for i in range(start,min(start+block,count))]
        # Reorder only inside one real block. No examples dropped or duplicated.
        out.extend(sorted(part,key=lambda ex:observed_batch_key(ex) or 0))
    return out

def move(x,device):
    if torch.device(device).type=='cuda' and x.device.type=='cpu':
        return x.pin_memory().to(device,non_blocking=True)
    return x.to(device)
