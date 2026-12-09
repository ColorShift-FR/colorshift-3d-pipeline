"""Candidate discovery only: public metadata, never automatic download or rights approval."""
import json,re
from urllib.parse import urlencode,urlparse
from urllib.request import Request,urlopen
from urllib.error import URLError
ALLOWED={'CC-BY-4.0','CC-BY-3.0','CC0-1.0'}
def license_id(url):
    if not isinstance(url,str):return None
    p=urlparse(url)
    if p.scheme not in ('http','https') or p.hostname not in ('creativecommons.org','www.creativecommons.org'):return None
    path=p.path.strip('/').split('/')
    if path[:2]==['publicdomain','zero'] and len(path)>=3 and path[2]=='1.0':return 'CC0-1.0'
    if path[:2]==['licenses','by'] and len(path)>=3 and path[2] in ('3.0','4.0'):return 'CC-BY-'+path[2]
    return None
def candidates(data):
    results=[]
    for item in data.get('results',[]):
        if not isinstance(item,dict) or item.get('isDownloadable') is not True:continue
        lic=item.get('license')
        if not isinstance(lic,dict):continue
        kind=license_id(lic.get('url'))
        if kind not in ALLOWED:continue
        uid=item.get('uid')
        if not isinstance(uid,str) or not re.fullmatch('[a-fA-F0-9]{32}',uid):continue
        title=item.get('name')
        author=(item.get('user') or {}).get('username') if isinstance(item.get('user'),dict) else None
        if not isinstance(title,str) or not title or not isinstance(author,str) or not author:continue
        # Always construct an official page URL from a validated identifier.
        results.append({'title':title[:200],'author':author[:100],'license_advertised':kind,'url':'https://sketchfab.com/3d-models/'+uid,'uid':uid,'identity_verified':False,'rights_verified':False})
    return results[:10]
def search(name,opener=urlopen):
    query=urlencode({'type':'models','q':name,'downloadable':'true'})
    req=Request('https://api.sketchfab.com/v3/search?'+query,headers={'Accept':'application/json','User-Agent':'ColorShift source discovery'})
    with opener(req,timeout=12) as res:
        raw=res.read(2_000_001)
    if len(raw)>2_000_000:raise ValueError('Provider response too large')
    return candidates(json.loads(raw))
def discover(name,folder):
    try:
        found=search(name)
        data={'provider':'Sketchfab','status':'CANDIDATES_ONLY' if found else 'NO_VERIFIED_LICENSE_METADATA','candidates':found}
    except (OSError,ValueError,TypeError,AttributeError,URLError):
        data={'provider':'Sketchfab','status':'PROVIDER_UNAVAILABLE','candidates':[]}
    (folder/'source-candidates.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Recherche Sketchfab : '+data['status'])
    for i,c in enumerate(data['candidates'],1):
        # Strip control characters in third-party text before rendering to console.
        safe=lambda s:''.join(ch for ch in s if ch.isprintable())
        print(f"{i}. {safe(c['title'])} | {safe(c['author'])} | {c['license_advertised']}\n   {c['url']}")
    print('Sources candidates uniquement. Identite, licence et droits tiers a verifier. Aucun telechargement automatique.')
    return data
