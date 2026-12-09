"""Private SQLite reference index; unverified raw scans are not identified vehicles."""
import json,re,sqlite3,unicodedata,difflib
from pathlib import Path
from cs_dataset import safe_path,digest
from cs_3drealcar_inventory import inventory
ROOT=Path(__file__).resolve().parents[1]
DB=ROOT/'local'/'reference-index.sqlite'
MANIFEST=ROOT/'source'/'training'/'dataset.json'
def normalize(s):
    return ' '.join(re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',s).casefold()))
def build(db=DB,manifest=MANIFEST,scan_root=None,include_library=True,include_scans=True):
    db.parent.mkdir(parents=True,exist_ok=True)
    tmp=db.with_suffix('.tmp.sqlite');tmp.unlink(missing_ok=True)
    con=sqlite3.connect(tmp)
    try:
        con.executescript('CREATE TABLE refs (name TEXT, key TEXT, path TEXT, source TEXT, sha TEXT, sample TEXT, split TEXT, group_name TEXT); CREATE INDEX name_index ON refs(key); CREATE TABLE scans (id TEXT, mesh TEXT, photos INTEGER, camera_pairs INTEGER, state TEXT);')
        records=[]
        if manifest.is_file():
            data=json.loads(manifest.read_text(encoding='utf-8-sig'))
            for r in data['samples']:
                if r.get('identity_verified') is False:continue
                proof=safe_path(manifest.parent,r['license_proof'])
                if r.get('training_rights_reviewed') is not True or digest(proof)!=r.get('license_sha256'):continue
                for source,images in [('reviewed_render',r['images']),('approved_photo',r.get('reference_images',[]))]:
                    for rel in images:
                        path=safe_path(manifest.parent,rel)
                        records.append((r['name'],normalize(r['name']),str(path),source,digest(path),r['id'],r['split'],r['group']))
        if include_library:
            from cs_reference_download import CONFIG,verified_catalog_rows
            from cs_web_photos import approved_rows
            if CONFIG.is_file():
                cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
                if cfg.get('approved_for_observation') is True:
                    root=Path(cfg['root']).resolve()
                    if root.is_dir():
                        approved=set(cfg.get('approved_files') or [])
                        rows=[r for r in verified_catalog_rows(root)[0] if r['id']+':'+r['sha256'] in approved and (not r['license'].startswith('CC-BY-SA-') or cfg.get('allow_sharealike') is True)]
                        rows+=approved_rows(root,rows)
                        for r in rows:
                            path=safe_path(root,r['file'])
                            if digest(path)==r['sha256']:
                                records.append((r['name'],normalize(r['name']),str(path),'approved_photo',r['sha256'],r['id'],r['split'],r['group']))
        con.executemany('INSERT INTO refs VALUES (?,?,?,?,?,?,?,?)',records)
        scan_root=scan_root if scan_root is not None else Path.home()/'Downloads'/'0-200'
        if include_scans and scan_root.is_dir():
            data=inventory(scan_root)
            con.executemany('INSERT INTO scans VALUES (?,?,?,?,?)',[(r['scan_id'],r['candidate_mesh'],r['images'],r['paired_camera_files'],'UNREVIEWED') for r in data['scans']])
        con.commit()
        counts={'references':len(records),'identities':con.execute('SELECT COUNT(DISTINCT key) FROM refs').fetchone()[0],'raw_scans':con.execute('SELECT COUNT(*) FROM scans').fetchone()[0]}
    finally:con.close()
    tmp.replace(db);return counts
def search(name,db=DB):
    with sqlite3.connect(db) as con:
        con.row_factory=sqlite3.Row
        rows=[dict(r) for r in con.execute('SELECT * FROM refs WHERE key=? ORDER BY source, sample,path',(normalize(name),))]
        names=[r[0] for r in con.execute('SELECT DISTINCT name FROM refs')]
    valid=[r for r in rows if Path(r['path']).is_file() and digest(Path(r['path']))==r['sha']]
    return valid,difflib.get_close_matches(name,names,n=5,cutoff=.45)
if __name__=='__main__':print(json.dumps(build(),indent=2),flush=True)
