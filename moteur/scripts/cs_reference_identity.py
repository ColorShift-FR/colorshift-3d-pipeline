"""Conservative weak matching of catalogue photographs, not identity verification.

A catalogue generation is not an individual vehicle. Never pair different
photographers, conflicting body-style hints, or strongly conflicting paint
colors. Missing evidence falls back to single-image reconstruction.
"""
import re,unicodedata
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image

def normalized(value):
    text=unicodedata.normalize('NFKD',str(value or '').casefold())
    return ' '.join(re.findall(r'[a-z0-9]+',''.join(c for c in text if not unicodedata.combining(c))))

def author_key(row):
    return normalized(row.get('author'))

BODY_HINTS={
    'medical':r'\b(ambulance|krankenwagen|rettungswagen|sanka|ambulancia)\b',
    'hearse':r'\b(hearse|funeral|corbillard|bestattungswagen|leichenwagen)\b',
    'highroof':r'\b(high roof|highroof|hochdach|toit sureleve|raised roof|camper|wohnmobil|motorhome)\b',
    'wagon':r'\b(station wagon|estate|kombi|break|touring|sw|avant)\b',
    'sedan':r'\b(sedan|saloon|berline|stufenheck)\b',
    'coupe':r'\b(coupe|coupé)\b',
    'convertible':r'\b(cabriolet|convertible|roadster|spider|spyder)\b',
    'hatch':r'\b(hatchback|schragheck)\b',
    'pickup':r'\b(pick up|pickup|pritsche)\b',
    'van':r'\b(panel van|van|fourgon|kastenwagen|minibus|transporter)\b',
    'service':r'\b(police|taxi|fire engine|feuerwehr|pompier|service vehicle|rally|race car|rennauto)\b',
}
BODY_HINTS={k:re.compile(v) for k,v in BODY_HINTS.items()}
def body_hints(row):
    title=normalized(str(row.get('title') or '')+' '+str(row.get('source_category') or ''))
    return frozenset(k for k,pattern in BODY_HINTS.items() if pattern.search(title))

@lru_cache(maxsize=8192)
def paint_signature(path,checksum):
    try:
        with Image.open(path) as im:
            im=im.convert('RGBA').resize((96,96),Image.Resampling.BOX)
            rgba=np.asarray(im)
            hsv=np.asarray(im.convert('RGB').convert('HSV'))
        mask=rgba[:,:,3]>=220
        if int(mask.sum())<100:return None
        h,s,v=(hsv[:,:,i][mask] for i in range(3))
        chromatic=(s>=64)&(v>=55)
        fraction=float(chromatic.mean())
        hist=np.bincount((h[chromatic].astype(np.int32)*12//256),minlength=12).astype(float)
        if hist.sum():
            hist=hist/hist.sum()
            hist=.6*hist+.2*np.roll(hist,1)+.2*np.roll(hist,-1)
        # Windows, wheels and reflections can dominate hue. Compare brightness
        # independently, including the brighter body panels, even for chromatic cars.
        neutral=(s<90)
        values=v[neutral] if int(neutral.sum())>=100 else v
        levels=tuple(float(x)/255 for x in np.quantile(values,[.50,.75,.90]))
        return fraction,tuple(hist.tolist()),levels
    except (OSError,ValueError,TypeError):return None

def compatible(a,b):
    if a.get('group')!=b.get('group') or a.get('split')!=b.get('split'):return False
    if not author_key(a) or author_key(a)!=author_key(b):return False
    if body_hints(a)!=body_hints(b):return False
    x=paint_signature(str(a.get('target','')),str(a.get('weak_mask_sha256',a.get('sha256',''))))
    y=paint_signature(str(b.get('target','')),str(b.get('weak_mask_sha256',b.get('sha256',''))))
    if x is None or y is None:return False
    # Compare foreground colors only; don't compare image shape, which varies
    # with the viewpoint. This can reject good pairs but never proves identity.
    # A silver car and a black car are not interchangeable, even if reflections
    # in both contain blue hues. Prefer false rejection to contradictory supervision.
    gaps=np.abs(np.asarray(x[2])-np.asarray(y[2]))
    if gaps[0]>.19 or (gaps[1]>.19 and gaps[2]>.14) or gaps.mean()>.18:return False
    if max(x[0],y[0])>=.18:
        if min(x[0],y[0])<.08:return False
        if float(np.minimum(x[1],y[1]).sum())<.35:return False
    return True

def coherent_references(target,pool,limit=5):
    refs=[]
    for row in pool:
        if row.get('sha256')==target.get('sha256') or row.get('path')==target.get('path'):continue
        if any(row.get('sha256')==r.get('sha256') for r in refs):continue
        if compatible(target,row) and all(compatible(row,r) for r in refs):
            refs.append(row)
            if len(refs)>=limit:break
    return refs

def coherent_groups(rows,min_resolution=0):
    by={}
    for row in rows:by.setdefault(row['group'],[]).append(row)
    return {group for group,pool in by.items() if len(pool)>=3
            and any(target.get('weak_mask_quality',{}).get('target_resolution',256)>=min_resolution
                    and len(coherent_references(target,pool,2))>=2 for target in pool)}
