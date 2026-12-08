"""Cross-platform GLB optimization. Node entrypoint avoids Windows .cmd shell issues."""
import argparse,json,shutil,subprocess,tempfile,struct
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
def glb_json(path):
    with Path(path).open('rb') as f:
        magic,version,total,n,kind=struct.unpack('<4sIIII',f.read(20))
        if magic!=b'glTF' or version!=2 or kind!=0x4e4f534a:raise ValueError('Invalid GLB')
        return json.loads(f.read(n))

def decode(src,dst):
    data=glb_json(src)
    cmd='ktxdecompress' if any(i.get('mimeType')=='image/ktx2' for i in data.get('images',[])) else 'copy'
    subprocess.run(cli()+[cmd,str(src),str(dst)],check=True)
    decoded=glb_json(dst)
    if set(decoded.get('extensionsUsed',[]))&{'KHR_texture_basisu','EXT_meshopt_compression','KHR_draco_mesh_compression'} or any(i.get('mimeType')=='image/ktx2' for i in decoded.get('images',[])):
        raise ValueError('Compressed payload not decoded; cannot use for Blender QA')

def main():
    p=argparse.ArgumentParser();p.add_argument('input',nargs='?');p.add_argument('output',nargs='?');p.add_argument('level',nargs='?',default='medium',choices=['medium','high']);p.add_argument('--check',action='store_true');p.add_argument('--decode',action='store_true');p.add_argument('--codec',choices=['meshopt','draco'],default='meshopt');a=p.parse_args()
    command=cli()
    if a.check:
        subprocess.run(command+['--version'],check=True);return
    if not a.input or not a.output: p.error('input and output required')
    inp=str(Path(a.input).resolve());out=str(Path(a.output).resolve())
    if a.decode:
        decode(inp,out);return
    with tempfile.TemporaryDirectory(prefix='colorshift-') as tmp:
        r=str(Path(tmp)/'resized.glb');k=str(Path(tmp)/'ktx.glb')
        codec_args=['meshopt',k,out,'--level',a.level] if a.codec=='meshopt' else ['draco',k,out]
        for args in [['resize',inp,r,'--width','2048','--height','2048'],['uastc',r,k],codec_args]:
            subprocess.run(command+args,check=True)
if __name__=='__main__':main()
