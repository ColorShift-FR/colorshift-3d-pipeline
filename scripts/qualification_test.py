"""Exercise the still-untested perceptual and compression tools on the existing local fixture.
No results are uploaded; this does not qualify BMW or release any vehicle."""
import json,os,sys,subprocess,struct,time,io
from pathlib import Path
from PIL import Image
from incidents import record,flush,classify
ROOT=Path(__file__).resolve().parents[1]
def glb_json(p):
    b=p.read_bytes()
    if b[:4]!=b'glTF':raise ValueError('Not a GLB')
    n,t=struct.unpack_from('<II',b,12)
    if t!=0x4e4f534a:raise ValueError('Missing JSON')
    return json.loads(b[20:20+n])
def add_test_texture(src,dst):
    # Independent synthetic compression fixture using an existing UV-bearing material.
    b=src.read_bytes();n=struct.unpack_from('<I',b,12)[0];d=glb_json(src);blob=bytearray(b[20+n+8:])
    img=Image.new('RGB',(64,64));img.putdata([(x*4,y*4,((x+y)%64)*4) for y in range(64) for x in range(64)])
    stream=io.BytesIO();img.save(stream,format='PNG');png=stream.getvalue()
    while len(blob)%4:blob.append(0)
    offset=len(blob);blob+=png
    view=len(d['bufferViews']);d['bufferViews'].append(dict(buffer=0,byteOffset=offset,byteLength=len(png)))
    images=d.setdefault('images',[]);i=len(images);images.append(dict(bufferView=view,mimeType='image/png'))
    textures=d.setdefault('textures',[]);t=len(textures);textures.append(dict(source=i))
    ids={p['material'] for m in d['meshes'] for p in m['primitives'] if 'material' in p and 'TEXCOORD_0' in p['attributes']}
    if not ids:raise ValueError('No UV-bearing material')
    d['materials'][min(ids)].setdefault('pbrMetallicRoughness',{})['baseColorTexture']={'index':t}
    d['buffers'][0]['byteLength']=len(blob)
    while len(blob)%4:blob.append(0)
    j=json.dumps(d,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
    dst.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(blob))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(blob),0x004e4942)+blob)
def main():
    os.chdir(ROOT)
    candidates=sorted((ROOT/'experiments/runs').glob('local-test-*/report.json'),reverse=True)
    if not candidates:print('Executer TESTER.bat avant la qualification.');return 2
    fixture=candidates[0].parent
    out=ROOT/'experiments/runs'/('qualification-'+time.strftime('%Y%m%d-%H%M%S'));out.mkdir()
    report={'test_only':True,'release':'BLOCKED','perceptual':'NOT_RUN','compression':'NOT_RUN'}
    def run(stage,cmd):
        print('Qualification:',stage,flush=True)
        p=subprocess.run(list(map(str,cmd)),capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=3600)
        (out/(stage+'.log')).write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
        if p.returncode:
            record('metrics' if stage=='perceptual' else 'optimize',classify(p.stdout+'\n'+p.stderr));p.check_returncode()
        return p.stdout
    try:
        try:
            rows=json.loads(run('perceptual',[sys.executable,'scripts/evaluate_set.py',fixture/'reference',fixture/'candidate']))
            report.update(perceptual='MEASURED',dino_min=min(r['dino'] for r in rows),lpips_max=max(r['lpips'] for r in rows),all_views_pass=all(r['pass'] for r in rows))
            if not report['all_views_pass']:record('metrics','QUALITY_GATE_FAILED')
        except Exception as e:
            report['perceptual']='FAILED';print(type(e).__name__);record('metrics',classify(e))
        try:
            textured=out/'synthetic-textured.glb';compressed=out/'synthetic-compressed.glb'
            add_test_texture(fixture/'TEST_ONLY_sedan.glb',textured)
            run('compression',[sys.executable,'scripts/optimize.py',textured,compressed,'medium'])
            run('validator',['node','scripts/validate.cjs',compressed])
            d=glb_json(compressed)
            if 'EXT_meshopt_compression' not in d.get('extensionsUsed',[]) or not d.get('images') or any(i.get('mimeType')!='image/ktx2' for i in d['images']):raise ValueError('Required compressed extensions missing')
            decoded=out/'synthetic-decoded.glb'
            run('decompression',[sys.executable,'scripts/optimize.py',compressed,decoded,'--decode'])
            run('decoded-validator',['node','scripts/validate.cjs',decoded])
            report.update(compression='VALIDATED_SYNTHETIC',compressed_bytes=compressed.stat().st_size)
        except Exception as e:
            report['compression']='FAILED';print(type(e).__name__);record('optimize',classify(e))
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps(report,indent=2));flush()
    return int(report['perceptual']!='MEASURED' or report['compression']!='VALIDATED_SYNTHETIC' or not report.get('all_views_pass'))
if __name__=='__main__':raise SystemExit(main())
