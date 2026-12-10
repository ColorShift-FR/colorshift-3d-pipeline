"""Local, non-generative object detector used only to gate irreversible photo cleanup."""
import math
from PIL import Image,ImageOps

DETECTOR='FasterRCNN_MobileNet_V3_Large_FPN_COCO_V1'
MIN_CONFIDENCE=.85
OTHER_CONFIDENCE=.40
VEHICLES={'car','truck','bus','motorcycle'}
TARGETS={'car','truck'}

def same_detection(a,b):
    # Near-identical overlapping boxes can be class aliases (car/truck).
    # Never merge side-by-side vehicles, or a small box inside a large one.
    x1,y1,x2,y2=a[2:6];u1,v1,u2,v2=b[2:6]
    inter=max(0,min(x2,u2)-max(x1,u1))*max(0,min(y2,v2)-max(y1,v1))
    union=a[-1]+b[-1]-inter
    return union>0 and inter/union>=.70

def classify(boxes,labels,scores,categories,width,height,training=False):
    """Conservative bounding-box proxy for one complete, dominant exterior vehicle."""
    if width<=0 or height<=0:return False,'invalid_dimensions',0.
    vehicles=[]
    for box,label,score in zip(boxes,labels,scores):
        if not math.isfinite(float(score)) or not all(math.isfinite(float(x)) for x in box):
            raise ValueError('Nonfinite detector output')
        if not 0<=int(label)<len(categories):raise ValueError('Invalid detector label')
        kind=categories[int(label)]
        if kind not in VEHICLES or score<(.30 if training else OTHER_CONFIDENCE):continue
        x1,y1,x2,y2=[float(x) for x in box]
        x1,x2=x1/width,x2/width;y1,y2=y1/height,y2/height
        w,h=x2-x1,y2-y1
        if w<=0 or h<=0:continue
        vehicles.append((float(score),kind,x1,y1,x2,y2,w*h))
    if not vehicles:return False,'no_vehicle',0.
    # Choose the largest detected vehicle, not a high-confidence background car.
    qualified=[v for v in vehicles if v[1] in TARGETS and v[0]>=.50] if training else vehicles
    if not qualified:return False,'uncertain_vehicle',max(v[0] for v in vehicles)
    main=max(qualified,key=lambda v:v[-1])
    score,kind,x1,y1,x2,y2,area=main
    if kind not in TARGETS or score<(.50 if training else MIN_CONFIDENCE):return False,'uncertain_vehicle',score
    if training:
        if min(x1,y1,1-x2,1-y2)<.005:return False,'possible_crop',score
        if not .055<=area<=.95 or x2-x1<.20 or y2-y1<.12:return False,'vehicle_size',score
    else:
        if min(x1,y1,1-x2,1-y2)<.025:return False,'possible_crop',score
        if not .14<=area<=.80 or x2-x1<.32 or y2-y1<.24:return False,'vehicle_size',score
        if abs((x1+x2)/2-.5)>.23 or abs((y1+y2)/2-.5)>.23:return False,'off_center',score
    for v in vehicles:
        if v is main or (training and same_detection(v,main)):continue
        # Reject substantial secondary vehicles, while allowing tiny distant background traffic.
        if v[-1]>=(max(.04,.40*area) if training else max(.015,.07*area)):return False,'multiple_vehicles',score
    return True,'dominant_vehicle',score

def person_near_vehicle(box,persons):
    """Reject people overlapping or near the expanded vehicle crop.
    All coordinates normalized. Not a guarantee of anonymity.
    """
    if box is None:return bool(persons)
    x,y,u,v=box;dx=.12*(u-x);dy=.12*(v-y)
    return any(min(u+dx,b[2])>max(x-dx,b[0]) and min(v+dy,b[3])>max(y-dy,b[1]) for b in persons)

class VehicleDetector:
    def __init__(self,device=None):
        import torch
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn,FasterRCNN_MobileNet_V3_Large_FPN_Weights
        self.torch=torch
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
        self.categories=weights.meta['categories']
        self.transform=weights.transforms()
        print('Filtre de qualite local : '+DETECTOR+' / '+self.device,flush=True)
        self.model=fasterrcnn_mobilenet_v3_large_fpn(weights=weights,weights_backbone=None,min_size=640,max_size=960).eval().to(self.device)
    def inspect(self,paths):
        return [r['decision'] for r in self.inspect_details(paths)]
    def inspect_details(self,paths,training=False):
        tensors=[];sizes=[]
        for path in paths:
            with Image.open(path) as im:
                im=ImageOps.exif_transpose(im).convert('RGB')
                im.thumbnail((1200,1200),Image.Resampling.LANCZOS)
                sizes.append(im.size)
                tensors.append(self.transform(im).to(self.device))
        with self.torch.inference_mode():
            result=self.model(tensors)
        if len(result)!=len(paths):raise ValueError('Incomplete detector output')
        details=[]
        for r,(w,h) in zip(result,sizes):
            boxes=r['boxes'].cpu().tolist();labels=r['labels'].cpu().tolist();scores=r['scores'].cpu().tolist()
            decision=classify(boxes,labels,scores,self.categories,w,h,training=training)
            possible=[b for b,l,s in zip(boxes,labels,scores) if self.categories[l] in TARGETS and s>=(.50 if training else MIN_CONFIDENCE)]
            main=max(possible,key=lambda b:(b[2]-b[0])*(b[3]-b[1])) if possible else None
            box=[main[0]/w,main[1]/h,main[2]/w,main[3]/h] if main is not None and decision[0] else None
            persons=[[b[0]/w,b[1]/h,b[2]/w,b[3]/h] for b,l,s in zip(boxes,labels,scores) if self.categories[l]=='person' and s>=.5]
            details.append({'decision':decision,'box':box,'person_detected':bool(persons),'person_near_vehicle':person_near_vehicle(box,persons)})
        return details
