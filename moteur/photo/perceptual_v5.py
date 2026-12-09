"""Optional frozen evaluators, never used as image generators.
Explicit opt-in allows downloading their public weights on first use.
"""
import os
import torch
from torch import nn
import torch.nn.functional as F

def composite(x):
    # Input is premultiplied RGBA in [-1,1]; composite on neutral gray.
    return x[:,:3]+(1-(x[:,3:4]+1)/2)

class Perceptual(nn.Module):
    def __init__(self):
        super().__init__()
        import lpips
        from transformers import AutoModel
        self.lpips=lpips.LPIPS(net='alex')
        self.dino=AutoModel.from_pretrained('facebook/dinov2-small',trust_remote_code=False)
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.requires_grad_(False)
        self.eval()
    def embedding(self,x):
        x=F.interpolate((x+1)/2,size=(224,224),mode='bilinear',align_corners=False,antialias=True)
        return F.normalize(self.dino(pixel_values=(x-self.mean)/self.std).last_hidden_state[:,0],dim=-1)
    def forward(self,pred,target):
        p,t=composite(pred),composite(target)
        # Keep autograd through predicted pixels; feature network weights remain frozen.
        lp=self.lpips(p,t).mean()
        with torch.no_grad():target_embedding=self.embedding(t)
        similarity=(self.embedding(p)*target_embedding).sum(-1).mean().clamp(-1,1)
        return lp,similarity

def load_perceptual(device):
    if os.environ.get('COLORSHIFT_PERCEPTUAL','0')!='1':
        print('LPIPS/DINO non actives : apprentissage RGB autorise, porte Photo vers 3D bloquee.',flush=True)
        return None
    try:
        return Perceptual().to(device).eval()
    except Exception as exc:
        # Explicit opt-in should never silently fall back to weaker metrics.
        raise RuntimeError('LPIPS/DINO indisponibles. Installer lpips et transformers dans .venv, verifier le cache et la connexion.') from exc
