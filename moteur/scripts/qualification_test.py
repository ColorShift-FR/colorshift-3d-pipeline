"""Exercise the still-untested perceptual and compression tools on the existing local fixture.
No results are uploaded; this does not qualify BMW or release any vehicle."""
import json,os,sys,subprocess,struct,time,io,copy
from pathlib import Path
from PIL import Image
from incidents import record,flush,classify,validator_codes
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
    prim=next((p for m in d['meshes'] for p in m['primitives'] if 'material' in p and 'TEXCOORD_0' in p['attributes']),None)
    if prim is None:raise ValueError('No UV-bearing primitive')
    # Texture only one primitive. Do not affect other meshes sharing its material without UVs.
    material=copy.deepcopy(d['materials'][prim['material']]);material['name']='CS_SyntheticTexture'
    material.setdefault('pbrMetallicRoughness',{})['baseColorTexture']={'index':t}
    prim['material']=len(d['materials']);d['materials'].append(material)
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
    report={'test_only':True,'release':'BLOCKED','perceptual':'NOT_RUN','compression':'NOT_RUN','trials':[]}
    def run(stage,cmd,env=None):
        print('Qualification:',stage,flush=True)
        p=subprocess.run(list(map(str,cmd)),env=env,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=3600)
        (out/(stage+'.log')).write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
        if p.returncode:
            if 'validator' in stage:
                codes=validator_codes(p.stdout)
                print('Validateur:',', '.join(codes),flush=True)
                for code in codes:record('validate',code)
            else:
                code=classify(p.stdout+'\n'+p.stderr)
                print('Erreur:',code,flush=True)
                record('metrics' if stage.startswith('perceptual') else ('photo' if stage.startswith('render') else 'optimize'),code)
            p.check_returncode()
        return p.stdout
    def measure(label,reference,candidate):
        rows=json.loads(run('perceptual-'+label,[sys.executable,'scripts/evaluate_set.py',reference,candidate]))
        (out/('metrics-'+label+'.json')).write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf-8')
        result=dict(trial=label,dino_min=min(r['dino'] for r in rows),lpips_max=max(r['lpips'] for r in rows),all_views_pass=all(r['pass'] for r in rows))
        report['trials'].append(result)
        print(json.dumps(result),flush=True)
        return result
    try:
        try:
            best=measure('existing',fixture/'reference',fixture/'candidate')
            # Same source, same round-tripped GLB, same cameras. One setting changes at a time.
            for samples,resolution in [(128,384),(256,384),(256,1024)]:
                if best['all_views_pass']:break
                label=f'{samples}s-{resolution}px'
                ref=out/('reference-'+label);cand=out/('candidate-'+label)
                env={**os.environ,'CS_SAMPLES':str(samples),'CS_RESOLUTION':str(resolution)}
                env.pop('CS_CAMERAS',None)
                run('render-ref-'+label,['blender','--disable-autoexec','-b',fixture/'neutral.blend','--python-exit-code','1','-P','scripts/render.py','--',ref],env)
                run('render-cand-'+label,['blender','--disable-autoexec','-b',fixture/'TEST_ONLY_sedan.blend','--python-exit-code','1','-P','scripts/render.py','--',cand],{**env,'CS_CAMERAS':str(ref/'cameras.json')})
                result=measure(label,ref,cand)
                if result['all_views_pass'] or result['dino_min']>best['dino_min']:best=result
            report.update(perceptual='MEASURED',**best)
            if not best['all_views_pass']:record('metrics','QUALITY_GATE_FAILED')
        except Exception as e:
            report['perceptual']='FAILED';print(type(e).__name__);record('metrics',classify(e))
        try:
            textured=out/'synthetic-textured.glb'
            add_test_texture(fixture/'TEST_ONLY_sedan.glb',textured)
            run('source-validator',['node','scripts/validate.cjs',textured])
            for codec,extension in [('meshopt','EXT_meshopt_compression'),('draco','KHR_draco_mesh_compression')]:
                try:
                    compressed=out/('synthetic-'+codec+'.glb')
                    run('compression-'+codec,[sys.executable,'scripts/optimize.py',textured,compressed,'medium','--codec',codec])
                    run('validator-'+codec,['node','scripts/validate.cjs',compressed])
                    d=glb_json(compressed)
                    if extension not in d.get('extensionsUsed',[]) or not d.get('images') or any(i.get('mimeType')!='image/ktx2' for i in d['images']):raise ValueError('Required compressed extensions missing')
                    decoded=out/('decoded-'+codec+'.glb')
                    run('decompression-'+codec,[sys.executable,'scripts/optimize.py',compressed,decoded,'--decode'])
                    run('decoded-validator-'+codec,['node','scripts/validate.cjs',decoded])
                    report.update(compression='VALIDATED_SYNTHETIC',codec=codec,compressed_bytes=compressed.stat().st_size)
                    break
                except (OSError,ValueError,subprocess.SubprocessError) as e:
                    print('Compression '+codec+' non validee : '+type(e).__name__,flush=True)
                    if not isinstance(e,subprocess.CalledProcessError):record('optimize',classify(e))
            if report['compression']!='VALIDATED_SYNTHETIC':report['compression']='FAILED'
        except Exception as e:
            report['compression']='FAILED';print(type(e).__name__)
            if not isinstance(e,subprocess.CalledProcessError):record('optimize',classify(e))
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps(report,indent=2));flush()
    return int(report['perceptual']!='MEASURED' or report['compression']!='VALIDATED_SYNTHETIC' or not report.get('all_views_pass'))
if __name__=='__main__':raise SystemExit(main())
