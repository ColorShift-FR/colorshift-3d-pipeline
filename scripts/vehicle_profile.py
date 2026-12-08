"""Vehicle-neutral, data-driven geometry contract; no guessed dimensions."""
import json,math,re,hashlib
from pathlib import Path
ROLES=('BodyPaint','RimPaint','Glass','Tire','Trim','Chrome','Lights','Interior')
DEFAULT_WHEELS=['FL','FR','RL','RR']
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(path):
    p=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if p.get('schema')!=1 or not isinstance(p.get('name'),str) or not p['name'].strip():raise ValueError('Invalid vehicle profile')
    if not isinstance(p.get('dimension_source'),str) or not p['dimension_source'].strip():raise ValueError('Missing dimension source')
    dims=p.get('dimensions_m',{})
    if set(dims)!={'length','width','height','wheelbase'} or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in dims.values()):raise ValueError('Invalid vehicle dimensions')
    if dims['wheelbase']>=dims['length']:raise ValueError('Invalid wheelbase')
    wheels=p.get('wheels',[])
    if not isinstance(wheels,list) or not 2<=len(wheels)<=32 or any(not isinstance(w,str) or not re.fullmatch('[A-Z][A-Z0-9_]{0,15}',w) for w in wheels) or len(set(wheels))!=len(wheels):raise ValueError('Invalid wheel names')
    axles=p.get('axles',[])
    if not isinstance(axles,list) or len(axles)<2 or any(not isinstance(a,list) or not a for a in axles) or sorted(w for a in axles for w in a)!=sorted(wheels):raise ValueError('Invalid ordered axle groups')
    roles=p.get('materials',[])
    if not isinstance(roles,list) or not set(roles)<=set(ROLES) or len(roles)!=len(set(roles)) or not {'BodyPaint','Tire','RimPaint'}<=set(roles):raise ValueError('Invalid material roles')
    return p
def dimensions(p):
    return [p['dimensions_m'][k] for k in ('length','width','height','wheelbase')]
def check_dimensions(actual,p):
    expected=dimensions(p)
    if len(actual)!=4 or any(not math.isfinite(a) or abs(a/e-1)>.01 for a,e in zip(actual,expected)):raise ValueError('Dimensions outside tolerance: '+str(actual))
    return expected
def slug(name):
    value=re.sub(r'[^a-z0-9]+','-',name.lower()).strip('-')[:72].strip('-')
    if not value:raise ValueError('Vehicle identifier needs letters or numbers')
    return value+'-'+hashlib.sha256(name.strip().casefold().encode()).hexdigest()[:8]
