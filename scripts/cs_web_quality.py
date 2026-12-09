"""Conservative technical prefilter. No semantic claim and no pretrained weights."""
import numpy as np
from PIL import Image,ImageOps
FILTER_VERSION=1

def inspect_image(image):
    im=ImageOps.exif_transpose(image).convert('RGB')
    w,h=im.size
    result={'filter_version':FILTER_VERSION,'width':w,'height':h}
    if min(w,h)<480 or max(w,h)<800:return False,'resolution',result
    if not .75<=w/h<=2.6:return False,'aspect_ratio',result
    im.thumbnail((640,640),Image.Resampling.LANCZOS)
    a=np.asarray(im.convert('L'),dtype=np.float32)
    center=a[1:-1,1:-1]
    lap=a[:-2,1:-1]+a[2:,1:-1]+a[1:-1,:-2]+a[1:-1,2:]-4*center
    # Fixed scale, robust central-region contrast and edge energy.
    y,x=a.shape;cy,cx=y//5,x//5
    inner=lap[max(0,cy-1):y-cy-1,max(0,cx-1):x-cx-1]
    sharp=float(np.var(lap));central=float(np.var(inner))
    contrast=float(np.percentile(a,95)-np.percentile(a,5))
    dark=float((a<12).mean());bright=float((a>247).mean())
    result.update(sharpness=round(sharp,2),central_sharpness=round(central,2),contrast=round(contrast,2),dark_fraction=round(dark,4),bright_fraction=round(bright,4))
    if sharp<75 or central<65:return False,'blur_or_low_detail',result
    if contrast<55 or dark>.55 or bright>.65:return False,'exposure_or_contrast',result
    small=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
    bits=(small[:,1:]>small[:,:-1]).flatten()
    result['dhash']=format(sum(int(v)<<i for i,v in enumerate(bits)),'016x')
    return True,'technical_pass',result

def near_duplicate(a,b):
    return (int(a,16)^int(b,16)).bit_count()<=4
