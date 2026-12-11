"""Presentation only: preserve the learned premultiplied RGBA for geometry."""
import numpy as np
from PIL import Image
import torch

BACKGROUND=(200,200,200)

def tensor_image(t,background=None):
    """RGB tensors stay RGB; RGBA is unpremultiplied for internal PNGs."""
    x=((t.detach().cpu().float()+1)/2).clamp(0,1)
    if x.ndim!=3 or x.shape[0] not in (3,4):
        raise ValueError('Expected CHW RGB or RGBA')
    if x.shape[0]==4:
        a=x[3:4]
        rgb=torch.where(a>1e-4,x[:3]/a.clamp_min(1e-4),torch.zeros_like(x[:3])).clamp(0,1)
        if background is None:
            x=torch.cat([rgb,a],0)
        else:
            bg=x.new_tensor(background).view(3,1,1)/255
            x=rgb*a+bg*(1-a)
    return Image.fromarray((x.clamp(0,1).permute(1,2,0).numpy()*255).round().astype(np.uint8))

def flatten_image(im,background=BACKGROUND):
    """Flatten an existing straight-alpha image, retaining native dimensions."""
    rgba=im.convert('RGBA')
    bg=Image.new('RGBA',rgba.size,(*background,255))
    bg.alpha_composite(rgba)
    return bg.convert('RGB')

def save_photo_pair(path,t,background=BACKGROUND):
    raw=path.parent/'rgba'/path.name
    raw.parent.mkdir(parents=True,exist_ok=True)
    tensor_image(t).save(raw)
    tensor_image(t,background).save(path)
