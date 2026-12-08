"""Blender: neutralize paint and verify curated input."""
import bpy,sys,json
from mathutils import Vector
from pathlib import Path
s=bpy.context.scene
names=['BodyPaint','RimPaint','Glass','Tire','Trim','Chrome','Lights','Interior']
meshes=[o for o in s.objects if o.type=='MESH' and not o.hide_render]
if not meshes: raise ValueError('No meshes')
used={m.name for o in meshes for m in o.data.materials if m}
if not {'CS_'+n for n in names}<=used: raise ValueError('Missing required material')
if s.unit_settings.system!='METRIC' or abs(s.unit_settings.scale_length-1)>1e-6: raise ValueError('Expected metres')
pts=[o.matrix_world@Vector(v) for o in meshes for v in o.bound_box]
lo=[min(p[i] for p in pts) for i in range(3)]; hi=[max(p[i] for p in pts) for i in range(3)]
w=[s.objects.get('CS_Wheel_'+k) for k in ('FL','FR','RL','RR')]
if any(o is None or o.type!='EMPTY' or not o.children for o in w): raise ValueError('Four independent wheel pivots required')
centers=[o.matrix_world.translation for o in w]
if not (min(centers[0].x,centers[1].x)>max(centers[2].x,centers[3].x) and centers[0].y>centers[1].y and centers[2].y>centers[3].y): raise ValueError('Wheel axes or labels inconsistent')
wheelbase=(centers[0].x+centers[1].x-centers[2].x-centers[3].x)/2
width=s.get('CS_BodyWidthMeters')
if width is None: raise ValueError('Missing audited body width excluding mirrors')
actual=[hi[0]-lo[0],float(width),hi[2]-lo[2],wheelbase]; expected=[4.794,1.903,1.433,2.857]
if any(abs(a/e-1)>.01 for a,e in zip(actual,expected)): raise ValueError(f'Dimensions outside tolerance: {actual}')
if abs(lo[2])>.005 or abs((lo[0]+hi[0])/2)>.01 or abs((lo[1]+hi[1])/2)>.01: raise ValueError('Ground or centering invalid')
m=bpy.data.materials['CS_BodyPaint']; m.use_nodes=True
p=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
for key,value in [('Base Color',(.65,.65,.65,1)),('Coat Weight',.6),('Metallic',.4),('Roughness',.35)]:
    for l in list(p.inputs[key].links): m.node_tree.links.remove(l)
    p.inputs[key].default_value=value
out=Path(sys.argv[sys.argv.index('--')+1]).resolve(); out.parent.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out)); out.with_suffix('.dimensions.json').write_text(json.dumps(dict(actual=actual,expected=expected),indent=2))
