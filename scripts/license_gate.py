import hashlib,json,sys
from pathlib import Path

def verify(source, manifest):
    source=Path(source); manifest=Path(manifest); d=json.loads(manifest.read_text())
    for key in ('author','url','license','sha256','proof','reviewer'):
        if not isinstance(d.get(key),str) or not d[key].strip(): raise ValueError('Missing license field '+key)
    if d['license'] not in ('CC0-1.0','CC-BY-4.0','CC-BY-3.0','commercial-explicit'): raise ValueError('Unsupported license')
    for key in ('commercial_use','derivatives','web_distribution','third_party_rights_reviewed'):
        if d.get(key) is not True: raise ValueError('Rights not confirmed: '+key)
    with source.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=d['sha256']: raise ValueError('Source hash mismatch')
    proof=manifest.parent/d['proof']
    if not proof.is_file() or not proof.stat().st_size: raise ValueError('Missing evidence')
    return d
if __name__=='__main__': verify(*sys.argv[1:3]); print('Declared rights and hash verified; not a legal opinion')
