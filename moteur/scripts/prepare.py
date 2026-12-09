"""Blender: neutralize paint and verify curated input."""
import bpy,sys,json,os
from mathutils import Vector
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vehicle_profile import load,check_dimensions,digest
profile_path=os.environ.get('CS_PROFILE')
if not profile_path:raise ValueError('Vehicle profile required')
profile=load(profile_path)
s=bpy.context.scene
names=profile['materials']
meshes=[o for o in s.objects if o.type=='MESH' and not o.hide_render]
if not meshes: raise ValueError('No meshes')
used={m.name for o in meshes for m in o.data.materials if m}
if not {'CS_'+n for n in names}<=used: raise ValueError('Missing required material')
if s.unit_settings.system!='METRIC' or abs(s.unit_settings.scale_length-1)>1e-6: raise ValueError('Expected metres')
pts=[o.matrix_world@Vector(v) for o in meshes for v in o.bound_box]
lo=[min(p[i] for p in pts) for i in range(3)]; hi=[max(p[i] for p in pts) for i in range(3)]
w={k:s.objects.get('CS_Wheel_'+k) for k in profile['wheels']}
if any(o is None or o.type!='EMPTY' or not o.children or o.parent is not None for o in w.values()):raise ValueError('Independent wheel pivots required')
centers={k:o.matrix_world.translation for k,o in w.items()}
axles=[sum(centers[k].x for k in a)/len(a) for a in profile['axles']]
if any(a<=b for a,b in zip(axles,axles[1:])):raise ValueError('Wheel axle order inconsistent')
if all(k in centers for k in ('FL','FR','RL','RR')) and not (centers['FL'].y>centers['FR'].y and centers['RL'].y>centers['RR'].y):raise ValueError('Wheel labels inconsistent')
wheelbase=axles[0]-axles[-1]
width=s.get('CS_BodyWidthMeters')
if width is None:raise ValueError('Missing audited body width excluding mirrors')
actual=[hi[0]-lo[0],float(width),hi[2]-lo[2],wheelbase]
expected=check_dimensions(actual,profile)
s['CS_ProfileSHA256']=digest(profile_path)
if abs(lo[2])>.005 or abs((lo[0]+hi[0])/2)>.01 or abs((lo[1]+hi[1])/2)>.01: raise ValueError('Ground or centering invalid')
m=bpy.data.materials['CS_BodyPaint']; m.use_nodes=True
p=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
for key,value in [('Base Color',(.65,.65,.65,1)),('Coat Weight',.6),('Metallic',.4),('Roughness',.35)]:
    for l in list(p.inputs[key].links): m.node_tree.links.remove(l)
    p.inputs[key].default_value=value
out=Path(sys.argv[sys.argv.index('--')+1]).resolve(); out.parent.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out)); out.with_suffix('.dimensions.json').write_text(json.dumps(dict(actual=actual,expected=expected),indent=2))
