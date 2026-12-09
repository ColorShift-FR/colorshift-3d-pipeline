"""Local-only Blender preparation diagnostics. No network, no modification of scans."""
from pathlib import Path
from collections import Counter
import re
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'source'/'training'
GEOMETRY_REJECTIONS=(
    'Insufficient finite mesh vertices',
    'No reliable horizontal longitudinal axis',
    'No plausible 3D vehicle orientation',
    'Insufficient scan geometry',
    'No reliable foreground vehicle',
    'Multiple plausible foreground vehicles',
    'Invalid longitudinal span',
    'Degenerate mesh',
    'Bounding proportions inconsistent with an isolated upright passenger vehicle',
    'Possible background or stray geometry',
    'Empty or solid occupancy',
    'No vehicle meshes',
    'No evaluated triangles',
)
def error_signature(text):
    lines=text.splitlines()
    for line in reversed(lines):
        s=line.strip()
        if re.match(r'^(?:[A-Za-z_][\w.]*Error|[A-Za-z_][\w.]*Exception):',s):
            return s
    for line in reversed(lines):
        s=line.strip()
        if 'error' in s.casefold() or 'failed' in s.casefold():return s
    return 'Blender termine sans cause explicite dans le journal'
def known_geometry_failure(signature):
    return any(signature=='ValueError: '+reason for reason in GEOMETRY_REJECTIONS)
def tail(path,limit=24):
    with path.open('rb') as f:
        f.seek(0,2);size=f.tell();f.seek(max(0,size-65536))
        return '\n'.join(f.read().decode('utf-8',errors='replace').splitlines()[-limit:])
def collect(data=DATA):
    # Never read unrelated files. Prefer the actual last stage of each failed attempt.
    paths=[]
    for folder in data.glob('real-*'):
        if not folder.is_dir():continue
        for name in ('render.log','volume.log'):
            p=folder/name
            if p.is_file():
                paths.append(p);break
    return sorted(paths,key=lambda p:p.stat().st_mtime,reverse=True)
def main():
    paths=collect()
    if not paths:
        print('Aucun journal Blender de preparation trouve.');return 2
    latest=paths[0]
    groups=Counter()
    for path in paths[:150]:
        text=tail(path,80)
        groups[(path.name,error_signature(text))]+=1
    print('=== Diagnostic local de preparation 3D ===')
    print('Journaux examines : '+str(min(len(paths),150)))
    for (stage,reason),count in groups.most_common(10):
        print(f'{count} | {stage} | {reason}')
    print('\n=== Dernier journal : '+latest.name+' ===')
    print(tail(latest,40))
    print('\nAucun fichier source modifie. Aucun journal transmis automatiquement.')
    return 0
if __name__=='__main__':raise SystemExit(main())
