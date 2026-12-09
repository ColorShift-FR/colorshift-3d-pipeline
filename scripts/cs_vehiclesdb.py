"""VehiclesDB server-side resolver. No images, no training ingestion, no credential persistence."""
import json,os,re,time
from pathlib import Path
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.error import HTTPError,URLError
from urllib.parse import urljoin,urlsplit
from email.utils import parsedate_to_datetime
from datetime import datetime,timezone

BASE='https://vehiclesdb.com'
RESOLVE=BASE+'/api/v1/resolve'
CREDIT='Vehicle data by VehiclesDB'
CREDIT_URL=BASE
CREDIT_HTML='<a href="https://vehiclesdb.com">Vehicle data by VehiclesDB</a>'
ID=re.compile(r'^(car|van|truck|bus|motorcycle|moped)/[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*$')
class ResolverError(RuntimeError):
    def __init__(self,code,status=0):
        self.code=code;self.status=status
        super().__init__('VehiclesDB: '+code)
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
def api_key():
    return os.environ.get('VEHICLESDB_API_KEY','').strip()
def configured():return bool(api_key())
def validated_id(value):
    if not isinstance(value,str) or not ID.fullmatch(value):raise ResolverError('invalid_response_id')
    return value
def retry_seconds(value):
    try:return max(0,float(value))
    except (ValueError,TypeError):
        try:return max(0,(parsedate_to_datetime(value)-datetime.now(timezone.utc)).total_seconds())
        except (ValueError,TypeError,OverflowError):return 1
def same_api(url):
    p=urlsplit(url)
    return p.scheme=='https' and p.netloc=='vehiclesdb.com' and p.path.startswith('/api/v1/') and not p.fragment
def request_json(url,method='GET',payload=None,transport=None,sleep=time.sleep):
    key=api_key()
    if not key:raise ResolverError('missing_token',401)
    if not key.startswith('vdb_sk_'):raise ResolverError('private_key_required',403)
    transport=transport or build_opener(NoRedirect()).open
    redirects=0;retries=0;renamed=None
    while True:
        if not same_api(url):raise ResolverError('unsafe_redirect')
        req=Request(url,data=None if payload is None else json.dumps(payload).encode('utf-8'),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json','Accept':'application/json','User-Agent':'ColorShift/1'},method=method)
        try:
            with transport(req,timeout=20) as res:
                raw=res.read(1024*1024+1)
                if len(raw)>1024*1024:raise ResolverError('response_too_large')
                obj=json.loads(raw)
                if not isinstance(obj,dict):raise ResolverError('invalid_response')
                return obj,renamed
        except HTTPError as exc:
            with exc:
                try:d=json.loads(exc.read(65536))
                except (ValueError,UnicodeError):d={}
                code=d.get('error','http_'+str(exc.code)) if isinstance(d,dict) else 'http_'+str(exc.code)
                if exc.code==301 and code=='moved_permanently':
                    target=exc.headers.get('Location')
                    if not target or redirects>=3:raise ResolverError('invalid_redirect',301)
                    dest=urljoin(url,target)
                    if not same_api(dest):raise ResolverError('unsafe_redirect',301)
                    # Preserve the method for resolve; never forward credentials off origin.
                    new_id=exc.headers.get('VehiclesDB-Id')
                    if new_id:renamed=validated_id(new_id)
                    redirects+=1;url=dest;continue
                if exc.code==429 and code=='rate_limited' and retries<2:
                    delay=retry_seconds(exc.headers.get('Retry-After'))
                    # Avoid blocking a foreground worker indefinitely. Surface a long delay.
                    if delay>120:raise ResolverError('rate_limited_retry_later',429)
                    retries+=1;sleep(delay);continue
                # Includes insufficient_credits, authentication and validation errors.
                # Never echo the raw error body or credentials.
                raise ResolverError(str(code) if isinstance(code,str) and re.fullmatch(r'[a-z0-9_]{1,80}',code) else 'api_error',exc.code) from None
        except (URLError,TimeoutError,OSError) as exc:
            # No retry on unknown outcome: a resolve may already have consumed a credit.
            raise ResolverError('network_error') from None
        except (ValueError,UnicodeError):
            raise ResolverError('invalid_response') from None

def resolve(name,kind_hint='car',**kwargs):
    name=name.strip()
    if not name or len(name)>300:raise ResolverError('invalid_input')
    if kind_hint not in ('car','van','truck','bus','motorcycle','moped'):raise ResolverError('invalid_kind')
    data,renamed=request_json(RESOLVE,'POST',{'input':name,'kind_hint':kind_hint},**kwargs)
    match=data.get('match')
    alternatives=data.get('alternates',[])
    if not isinstance(alternatives,list) or (match is not None and not isinstance(match,dict)):raise ResolverError('invalid_response')
    if match is not None:
        validated_id(match.get('id'))
        if renamed and renamed!=match['id']:raise ResolverError('inconsistent_redirect')
    for candidate in alternatives:
        if not isinstance(candidate,dict):raise ResolverError('invalid_response')
        validated_id(candidate.get('id'))
    if type(data.get('ambiguous')) is not bool:raise ResolverError('invalid_response')
    return data

def choose_match(data,ask=input,emit=print):
    emit(CREDIT+' — '+CREDIT_URL)
    match=data.get('match')
    if match is not None and not data['ambiguous']:
        emit('Modele reconnu : '+match['id'])
        return validated_id(match['id'])
    options=[]
    for r in ([match] if match else [])+data.get('alternates',[]):
        ident=validated_id(r['id'])
        if ident not in options:options.append(ident)
    if not options:
        emit('Aucune correspondance fiable. Preciser la marque et le modele.')
        return None
    for i,ident in enumerate(options[:8],1):emit(f'{i}. {ident}')
    selected=ask('Choisir le modele exact (numero, vide = annuler) : ').strip()
    if not selected.isdecimal() or not 1<=int(selected)<=min(8,len(options)):return None
    return options[int(selected)-1]

def identity_record(ident,data):
    # Store only resolution fields, not enrichment or vehicle images.
    validated_id(ident)
    r=next((x for x in ([data['match']] if data.get('match') else [])+data.get('alternates',[]) if x.get('id')==ident),{})
    return {'id':ident,'source':'VehiclesDB','attribution':{'text':CREDIT,'url':CREDIT_URL,'html':CREDIT_HTML},'resolution':{'confidence':r.get('confidence'),'dataset_version':data.get('dataset_version'),'resolved_via':data.get('resolved_via',[]),'ambiguous':data.get('ambiguous')},**({'provider_attribution':data['attribution']} if 'attribution' in data else {})}
def save_request(path,record):
    data=json.loads(path.read_text(encoding='utf-8'))
    data['vehiclesdb']=record
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)
def refresh_id_from_redirect(path,old_id,new_id):
    """Call when a documented id-addressed endpoint returns a validated 301 successor."""
    validated_id(old_id);validated_id(new_id)
    data=json.loads(path.read_text(encoding='utf-8'))
    record=data.get('vehiclesdb',{})
    if record.get('id')!=old_id:raise ResolverError('stored_id_changed')
    record['id']=new_id
    save_request(path,record)
