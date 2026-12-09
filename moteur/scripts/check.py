import json,struct,sys,pathlib,os
from vehicle_profile import load
profile=load(os.environ['CS_PROFILE'])
p=pathlib.Path(sys.argv[1]); raw=p.read_bytes(); magic,version,length=struct.unpack_from('<4sII',raw)
if (magic,version,length)!=(b'glTF',2,len(raw)): raise ValueError('Invalid GLB header')
n,t=struct.unpack_from('<II',raw,12)
if t!=0x4e4f534a: raise ValueError('Missing JSON chunk')
d=json.loads(raw[20:20+n]); errors=[]
def check(ok,msg):
 if not ok: errors.append(msg)
check(len(raw)<=12_000_000,'size > 12 MB'); meshes=d.get('meshes',[]); nodes=d.get('nodes',[]); counts=[]
for mesh in meshes:
 tri=0
 for prim in mesh['primitives']:
  check(prim.get('mode',4)==4,'non-triangle primitive'); count=d['accessors'][prim.get('indices',prim['attributes']['POSITION'])]['count']; check(count%3==0,'invalid triangle count'); tri+=count//3
 counts.append(tri)
tri=sum(counts[o['mesh']] for o in nodes if 'mesh' in o); check(0<tri<=250000,'triangle count incl. instances')
materials=[m.get('name') for m in d.get('materials',[])]; required=profile['materials']
for name in required: check(materials.count('CS_'+name)==1,'material '+name)
for suffix in profile['wheels']:
 wheels=[n for n in nodes if n.get('name')=='CS_Wheel_'+suffix]
 check(len(wheels)==1 and 'mesh' not in wheels[0] and bool(wheels[0].get('children')),'wheel pivot '+suffix)
check(any(e in d.get('extensionsUsed',[]) for e in ['KHR_draco_mesh_compression','EXT_meshopt_compression']),'compression missing')
bin_start=20+n+8
for i in d.get('images',[]):
 check(i.get('mimeType')=='image/ktx2' and 'bufferView' in i,'image must be embedded KTX2')
 if i.get('mimeType')=='image/ktx2' and 'bufferView' in i:
  v=d['bufferViews'][i['bufferView']]; at=bin_start+v.get('byteOffset',0); blob=raw[at:at+v['byteLength']]
  if len(blob)<28 or blob[:12]!=bytes.fromhex('ab4b5458203230bb0d0a1a0a'): errors.append('invalid KTX2 header'); continue
  w,h=struct.unpack_from('<II',blob,20); check(0<w<=2048 and 0<h<=2048,'texture dimensions')
for m in d.get('materials',[]):
 if m.get('name')=='CS_BodyPaint':
  pbr=m.get('pbrMetallicRoughness',{}); c=pbr.get('baseColorFactor',[1,1,1,1]); check('baseColorTexture' not in pbr and max(c[:3])-min(c[:3])<.001 and min(c[:3])>=.5,'paint not light neutral/untextured'); check(m.get('extensions',{}).get('KHR_materials_clearcoat',{}).get('clearcoatFactor',0)>0,'clearcoat missing'); check('occlusionTexture' in m,'separate AO missing')
print(json.dumps({'bytes':len(raw),'triangles_node_instances':tri,'errors':errors},indent=2)); sys.exit(bool(errors))
