"""Cross-platform GLB optimization. Node entrypoint avoids Windows .cmd shell issues."""
import argparse,json,shutil,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def cli():
    package=ROOT/'node_modules'/'@gltf-transform'/'cli'/'package.json'
    if package.is_file():
        bin=json.loads(package.read_text(encoding='utf-8'))['bin']
        rel=bin if isinstance(bin,str) else bin['gltf-transform']
        node=shutil.which('node')
        if not node: raise RuntimeError('Node.js not found')
        return [node,str((package.parent/rel).resolve())]
    exe=shutil.which('gltf-transform')
    if exe and not exe.lower().endswith(('.cmd','.bat')): return [exe]
    raise RuntimeError('Install local npm dependencies: npm install --no-save @gltf-transform/cli@4 gltf-validator')
def main():
    p=argparse.ArgumentParser();p.add_argument('input',nargs='?');p.add_argument('output',nargs='?');p.add_argument('level',nargs='?',default='medium',choices=['medium','high']);p.add_argument('--check',action='store_true');a=p.parse_args()
    command=cli()
    if a.check:
        subprocess.run(command+['--version'],check=True);return
    if not a.input or not a.output: p.error('input and output required')
    inp=str(Path(a.input).resolve());out=str(Path(a.output).resolve())
    with tempfile.TemporaryDirectory(prefix='colorshift-') as tmp:
        r=str(Path(tmp)/'resized.glb');k=str(Path(tmp)/'ktx.glb')
        for args in [['resize',inp,r,'--width','2048','--height','2048'],['uastc',r,k],['meshopt',k,out,'--level',a.level]]:
            subprocess.run(command+args,check=True)
if __name__=='__main__':main()
