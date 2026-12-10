"""Non-generative instance segmentation, independent of destructive cleanup."""
import numpy as np
from PIL import Image,ImageOps

def box_iou(a,b):
    x,y,u,v=a;X,Y,U,V=b
    i=max(0,min(u,U)-max(x,X))*max(0,min(v,V)-max(y,Y))
    return i/max(1e-8,(u-x)*(v-y)+(U-X)*(V-Y)-i)

def prepare_mask(image,probability,box,original=None):
    import cv2
    arr=np.asarray(image.convert('RGB'));h,w=arr.shape[:2]
    prob=np.asarray(probability)
    if prob.shape!=(h,w) or not np.isfinite(prob).all():raise ValueError('Invalid instance mask')
    binary=(prob>=.5).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(binary,connectivity=8)
    if n<2:raise ValueError('Empty instance mask')
    i=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    main=labels==i
    fraction=float(main.sum()/max(1,binary.sum()))
    x,y,bw,bh,area=[int(v) for v in stats[i]]
    if fraction<.90 or min(x,y,w-x-bw,h-y-bh)<1:raise ValueError('Fragmented or clipped instance mask')
    if box_iou((x/w,y/h,(x+bw)/w,(y+bh)/h),box)<.65:raise ValueError('Mask and vehicle box disagree')
    cover=area/max(1,bw*bh)
    if not .25<=cover<=.98:raise ValueError('Unreliable mask coverage')
    # Retain original RGB pixels, rather than enlarging the detector thumbnail.
    source=original if original is not None else image
    sw,sh=source.size
    crop=(round(x*sw/w),round(y*sh/h),round((x+bw)*sw/w),round((y+bh)*sh/h))
    alpha=Image.fromarray((main*255).astype(np.uint8),'L').resize((sw,sh),Image.Resampling.BILINEAR)
    cut=source.convert('RGBA');cut.putalpha(alpha);cut=cut.crop(crop)
    native=max(cut.size)
    size=max([256]+[s for s in (512,1024,2048) if native>=int(s*.84375)])
    cut.thumbnail((int(size*.84375),int(size*.84375)),Image.Resampling.LANCZOS)
    out=Image.new('RGBA',(size,size));out.paste(cut,((size-cut.width)//2,(size-cut.height)//2))
    return out,dict(coverage=float(cover),component_fraction=fraction,mask_method='MASKRCNN_COCO_HR_V1',native_crop_long_edge=native,target_resolution=size)

class VehicleMask:
    def __init__(self,device=None):
        import torch
        from torchvision.models.detection import maskrcnn_resnet50_fpn,MaskRCNN_ResNet50_FPN_Weights
        self.torch=torch
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1
        self.categories=weights.meta['categories'];self.transform=weights.transforms()
        self.model=maskrcnn_resnet50_fpn(weights=weights,weights_backbone=None,min_size=640,max_size=960).eval().to(self.device)
    def cutout(self,path,box):
        with Image.open(path) as im:
            original=ImageOps.exif_transpose(im).convert('RGB')
            im=original.copy();im.thumbnail((960,960),Image.Resampling.LANCZOS)
        w,h=im.size
        with self.torch.inference_mode():r=self.model([self.transform(im).to(self.device)])[0]
        choices=[]
        for i,(b,l,s) in enumerate(zip(r['boxes'].cpu().tolist(),r['labels'].cpu().tolist(),r['scores'].cpu().tolist())):
            if self.categories[l] not in ('car','truck') or s<.60:continue
            iou=box_iou((b[0]/w,b[1]/h,b[2]/w,b[3]/h),box)
            if iou>=.65:choices.append((iou,s,i))
        if not choices:raise ValueError('No matching vehicle instance')
        i=max(choices)[2]
        return prepare_mask(im,r['masks'][i,0].cpu().numpy(),box,original=original)
