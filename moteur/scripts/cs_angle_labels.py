"""Human camera labels, tied to the exact original photo. No inferred labels."""
import json,re
from pathlib import Path

# Same order as VIEWS20; 0 = front (+X, white headlights in procedural
# corpus), 90 = vehicle left (+Y). Elevations are approximate.
VIEWS=((0,0),(60,0),(120,0),(180,0),(240,0),(300,0),
       (0,20),(60,20),(120,20),(180,20),(240,20),(300,20),
       (0,45),(180,45),(90,0),(270,0),(45,20),(135,20),(225,20),(315,20),(0,90))
NAMES={0:'Avant',45:'Trois-quarts avant gauche',60:'Trois-quarts avant gauche',
       90:'Profil gauche',120:'Trois-quarts arrière gauche',135:'Trois-quarts arrière gauche',
       180:'Arrière',225:'Trois-quarts arrière droit',240:'Trois-quarts arrière droit',
       270:'Profil droit',300:'Trois-quarts avant droit',315:'Trois-quarts avant droit'}
ID=re.compile(r'commons-[1-9][0-9]{0,20}\Z')
HASH=re.compile(r'[a-f0-9]{64}\Z')
def options():
    return [{'index':i,'az':a,'el':e,'label':f"{('Dessus' if e==90 else NAMES[a])} · {a}° / hauteur {e}°"} for i,(a,e) in enumerate(VIEWS)]
def valid_index(value):
    return type(value) is int and 0<=value<len(VIEWS)
def read_label(root,row):
    ident=row.get('id');sha=row.get('sha256')
    if not isinstance(ident,str) or not ID.fullmatch(ident) or not isinstance(sha,str) or not HASH.fullmatch(sha):return None
    try:
        data=json.loads((Path(root)/(ident+'.json')).read_text(encoding='utf-8'))
        if not isinstance(data,dict) or data.get('id')!=ident or data.get('sha256')!=sha:return None
        index=data.get('angle')
        return index if valid_index(index) else None
    except (OSError,ValueError):return None
def attach_labels(rows,root):
    return [{**r,'angle_index':read_label(root,r)} for r in rows]
def angle(row):
    i=row.get('angle_index')
    return VIEWS[i] if valid_index(i) else None
def distant_indices(index,min_az=90):
    a,e=VIEWS[index]
    return [i for i,(b,f) in enumerate(VIEWS) if min((a-b)%360,(b-a)%360)>=min_az and abs(e-f)<=20]


def weak_angle(row):
    """Conservative title hint for training only, never a validation label.
    Return the original label index, or None when viewpoint/side is ambiguous.
    """
    import unicodedata
    raw=str(row.get('title') or '')
    text=unicodedata.normalize('NFKD',raw.casefold())
    text=' '.join(re.findall(r'[a-z0-9]+',''.join(c for c in text if not unicodedata.combining(c))))
    rules=(
        (14,r'\b(left side view|left profile view|profil gauche|linke seitenansicht)\b'),
        (15,r'\b(right side view|right profile view|profil droit|rechte seitenansicht)\b'),
        (16,r'\b(front left three quarter|front left 3 4|trois quarts avant gauche|3 4 avant gauche)\b'),
        (19,r'\b(front right three quarter|front right 3 4|trois quarts avant droit|3 4 avant droit)\b'),
        (17,r'\b(rear left three quarter|rear left 3 4|trois quarts arriere gauche|3 4 arriere gauche)\b'),
        (18,r'\b(rear right three quarter|rear right 3 4|trois quarts arriere droit|3 4 arriere droit)\b'),
        (0,r'\b(front view|vue de face|vue avant|frontansicht|vorderansicht)\b'),
        (3,r'\b(rear view|back view|vue arriere|heckansicht|ruckansicht)\b'),
    )
    matches=[i for i,pattern in rules if re.search(pattern,text)]
    if len(matches)!=1:return None
    i=matches[0]
    if i in (0,3) and re.search(r'\b(three quarter|3 4|trois quarts|schrag|left|right|gauche|droit)\b',text):return None
    return i

def training_label(row):
    i=row.get('angle_index')
    if valid_index(i):return i
    if row.get('manual_angle_override'):return None
    auto=row.get('cfv_angle')
    return auto if row.get('split')=='train' and valid_index(auto) and auto!=20 else weak_angle(row)
