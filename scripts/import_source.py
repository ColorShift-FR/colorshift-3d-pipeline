"""Import a user-acquired GLB; explicit semantic mapping, no invented geometry."""
import bpy,sys,json,math,os
from pathlib import Path
from mathutils import Vector,Matrix
from math import pi
a=sys.argv[sys.argv.index('--')+1:];mode,source,folder=a[:3];folder=Path(folder)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=source)
s=bpy.context.scene
objects=[o for o in s.objects if o.type=='MESH' and not o.hide_render]
if not objects:raise ValueError('No vehicle meshes')
if any(o.type=='ARMATURE' for o in s.objects) or any(o.animation_data for o in objects):raise ValueError('Rigged or animated source requires manual static preparation')
def bounds(obs):
    points=[o.matrix_world@Vector(v) for o in obs for v in o.bound_box]
    if not points:raise ValueError('Empty object group')
    return Vector(tuple(min(p[i] for p in points) for i in range(3))),Vector(tuple(max(p[i] for p in points) for i in range(3)))
def dump(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
def group(names):
    if not isinstance(names,list) or not names or len(set(names))!=len(names):raise ValueError('Empty or repeated object group')
    by={o.name:o for o in objects}
    return [by[name] for name in names]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vehicle_profile import load
profile=load(os.environ['CS_PROFILE'])
roles=profile['materials']
mats=sorted({m.name for o in objects for m in o.data.materials if m})
if mode=='inspect':
    data=[]
    for o in objects:
        lo,hi=bounds([o]);data.append(dict(name=o.name,materials=[m.name if m else None for m in o.data.materials],center=list((lo+hi)/2),dimensions=list(hi-lo),polygons=len(o.data.polygons)))
    dump(folder/'inventory.json',dict(materials=mats,objects=data))
    mapping=folder/'mapping.json'
    if not mapping.exists():
        dump(mapping,dict(reviewed=False,front_axis='',scale_to_length=False,body_width_objects=[],materials={m:'' for m in mats},canonical_materials={},wheels={k:dict(objects=[],tires=[]) for k in profile['wheels']}))
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/'inspection.blend'))
    raise SystemExit(0)
if mode!='prepare':raise ValueError('Unknown mode')
mapping=json.loads((folder/'mapping.json').read_text(encoding='utf-8-sig'))
if mapping.get('reviewed') is not True:raise ValueError('Semantic mapping not reviewed')
axes={'+X':0,'+Y':-pi/2,'-X':pi,'-Y':pi/2}
rot=Matrix.Rotation(axes[mapping['front_axis']],4,'Z')
# Detach mesh hierarchy while preserving the original world transforms.
world={o.name:o.matrix_world.copy() for o in objects}
for o in objects:o.parent=None;o.matrix_world=rot@world[o.name]
for o in list(s.objects):
    if o.type=='EMPTY':bpy.data.objects.remove(o,do_unlink=True)
bpy.context.view_layer.update()
lo,hi=bounds(objects)
factor=profile['dimensions_m']['length']/(hi.x-lo.x) if mapping.get('scale_to_length') is True else 1.0
if not math.isfinite(factor) or factor<=0:raise ValueError('Invalid source length')
transform=Matrix.Translation(Vector((-(lo.x+hi.x)/2,-(lo.y+hi.y)/2,-lo.z))*factor)@Matrix.Scale(factor,4)
for o in objects:o.matrix_world=transform@o.matrix_world
bpy.context.view_layer.update()
# Strict material selection; merging distinct materials is never silent.
assign=mapping['materials'];canonical=mapping['canonical_materials']
if set(assign)!=set(mats) or any(v not in roles for v in assign.values()):raise ValueError('Every source material must have an explicit role')
original={m.name:m for m in bpy.data.materials if m.name in mats}
chosen={}
for role in roles:
    names=[k for k,v in assign.items() if v==role]
    if not names:raise ValueError('Missing material role '+role)
    name=names[0] if len(names)==1 else canonical.get(role)
    if name not in names:raise ValueError('Canonical material must be explicitly selected for '+role)
    chosen[role]=original[name]
for o in objects:
    if o.data.users>1:o.data=o.data.copy()
    for i,m in enumerate(o.data.materials):
        if m is None:raise ValueError('Unassigned material slot: '+o.name)
        o.data.materials[i]=chosen[assign[m.name]]
for role,m in chosen.items():
    m.name='CS_'+role
    if m.name!='CS_'+role:raise ValueError('Duplicate target material '+role)
# Four independent wheel pivots, located by the explicitly selected tire geometry.
seen=set()
for k in ('FL','FR','RL','RR'):
    spec=mapping['wheels'][k];parts=group(spec['objects']);tires=group(spec['tires'])
    ids={o.name for o in parts}
    if not {o.name for o in tires}<=ids or ids&seen:raise ValueError('Overlapping wheel groups or tire not in group')
    seen|=ids
    lo,hi=bounds(tires)
    pivot=bpy.data.objects.new('CS_Wheel_'+k,None);s.collection.objects.link(pivot);pivot.location=(lo+hi)/2
    if pivot.name!='CS_Wheel_'+k:raise ValueError('Duplicate wheel pivot')
    bpy.context.view_layer.update()
    for o in parts:
        w=o.matrix_world.copy();o.parent=pivot;o.matrix_world=w
bpy.context.view_layer.update()
lo,hi=bounds(group(mapping['body_width_objects']));s['CS_BodyWidthMeters']=hi.y-lo.y
s.unit_settings.system='METRIC';s.unit_settings.scale_length=1
# Delete non-geometry imported lights/cameras (not the new wheel pivots).
for o in list(s.objects):
    if o.type in {'LIGHT','CAMERA'}:bpy.data.objects.remove(o,do_unlink=True)
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(folder/'prepared.blend'))
