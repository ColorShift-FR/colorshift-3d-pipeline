"""Compare independent RGBA render sets; no missing measure can pass."""
import argparse,json
from pathlib import Path
import numpy as np
import cv2
from skimage.metrics import structural_similarity
from PIL import Image

def geometric(x,y):
    if x.shape != y.shape: raise ValueError('image dimensions differ')
    m,n=x[:,:,3]>127,y[:,:,3]>127
    union=(m|n).sum(); iou=float((m&n).sum()/union) if union else 0.
    def gray(z):
        rgb=z[:,:,:3].copy(); rgb[z[:,:,3]<128]=128
        return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    g,h=gray(x),gray(y)
    yy,xx=np.where(m|n)
    if len(xx)==0: raise ValueError('empty silhouettes')
    sl=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
    e,f=cv2.Canny(g,60,120)[sl],cv2.Canny(h,60,120)[sl]
    ssim=float(structural_similarity(e,f,data_range=255))
    sift=cv2.SIFT_create(); kp,des=sift.detectAndCompute(g,m.astype('uint8')*255); kq,ds=sift.detectAndCompute(h,n.astype('uint8')*255)
    inliers=0.; matches=0
    if des is not None and ds is not None and len(ds)>=2:
        pairs=cv2.BFMatcher().knnMatch(des,ds,k=2)
        good=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<.75*b.distance]
        matches=len(good)
        if matches>=12:
            inliers=float(sum(np.linalg.norm(np.subtract(kp[a.queryIdx].pt,kq[a.trainIdx].pt))<=3 for a in good)/matches)
    return dict(iou=iou,edge_ssim=ssim,inliers=inliers,matches=matches)

class Perceptual:
    def __init__(self):
        import torch,lpips
        from transformers import AutoImageProcessor,AutoModel
        self.t=torch; self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.processor=AutoImageProcessor.from_pretrained('facebook/dinov2-small')
        self.model=AutoModel.from_pretrained('facebook/dinov2-small').eval().to(self.device)
        self.lpips=lpips.LPIPS(net='alex').eval().to(self.device)
    def __call__(self,x,y):
        def rgb(z):
            a=z[:,:,3:4]/255.; return (z[:,:,:3]*a+128*(1-a)).astype('uint8')
        a,b=map(rgb,(x,y)); t=self.t
        with t.inference_mode():
            batch=self.processor(images=[Image.fromarray(a),Image.fromarray(b)],return_tensors='pt').to(self.device)
            v=self.model(**batch).last_hidden_state[:,0]; d=t.nn.functional.cosine_similarity(v[:1],v[1:]).item()
            def tensor(z): return t.from_numpy(cv2.resize(z,(512,512))).permute(2,0,1).float()[None].to(self.device)/127.5-1
            p=self.lpips(tensor(a),tensor(b)).item()
        return dict(dino=float(d),lpips=float(p))

def evaluate(a,b,perceptual=True,net=None):
    a,b=Path(a),Path(b); names={f.name for f in a.glob('*.png')}
    if not 12<=len(names)<=24 or names!={f.name for f in b.glob('*.png')}: raise ValueError('expected 12–24 corresponding images')
    if json.loads((a/'cameras.json').read_text())!=json.loads((b/'cameras.json').read_text()): raise ValueError('camera mismatch')
    net=(net or Perceptual()) if perceptual else None; rows=[]
    for name in sorted(names):
        x,y=[np.array(Image.open(p/name).convert('RGBA')) for p in (a,b)]
        r={'image':name,**geometric(x,y),**(net(x,y) if net else {'dino':None,'lpips':None})}
        r['pass']=bool(r['iou']>=.98 and r['edge_ssim']>=.90 and r['matches']>=12 and r['inliers']>=.85 and r['dino'] is not None and r['dino']>=.92 and r['lpips'] is not None and np.isfinite(r['lpips']))
        rows.append(r)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('reference'); p.add_argument('candidate'); p.add_argument('--geometry-only',action='store_true'); a=p.parse_args()
    rows=evaluate(a.reference,a.candidate,not a.geometry_only); print(json.dumps(rows,indent=2)); raise SystemExit(not all(r['pass'] for r in rows))
