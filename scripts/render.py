import bpy, math, sys, json, os
from pathlib import Path
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cycles_device import configure_cycles
out=Path(sys.argv[sys.argv.index('--')+1]); out.mkdir(parents=True,exist_ok=True)
s=bpy.context.scene
meshes=[o for o in s.objects if o.type=='MESH' and not o.hide_render]
if not meshes: raise RuntimeError('No vehicle mesh')
pts=[o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
lo=Vector(tuple(min(p[i] for p in pts) for i in range(3))); hi=Vector(tuple(max(p[i] for p in pts) for i in range(3)))
center=(lo+hi)/2; radius=(hi-lo).length*1.35
fixed=json.loads(Path(os.environ['CS_CAMERAS']).read_text()) if os.environ.get('CS_CAMERAS') else None
if fixed: center=Vector(fixed['center']);radius=fixed['radius']
for o in list(s.objects):
 if o.type in {'LIGHT','CAMERA'}: bpy.data.objects.remove(o,do_unlink=True)
world=bpy.data.worlds.new('CS_Studio'); s.world=world; world.use_nodes=True; world.node_tree.nodes['Background'].inputs[0].default_value=(.7,.7,.7,1); world.node_tree.nodes['Background'].inputs[1].default_value=.7
for xyz in [(4,4,6),(-4,-4,6),(0,0,8)]:
 bpy.ops.object.light_add(type='AREA',location=center+Vector(xyz)); l=bpy.context.object; l.data.energy=1800; l.data.shape='DISK'; l.data.size=5; l.rotation_euler=(center-l.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add(); cam=bpy.context.object; s.camera=cam; cam.data.type='ORTHO'; cam.data.ortho_scale=(hi-lo).length*1.15
s.render.engine='CYCLES'; configure_cycles(s); s.cycles.samples=int(os.environ.get('CS_SAMPLES','32')); s.cycles.seed=42; s.cycles.use_denoising=os.environ.get('CS_DENOISE','1')=='1'
resolution=int(os.environ.get('CS_RESOLUTION','1024')); s.render.resolution_x=resolution; s.render.resolution_y=resolution; s.render.resolution_percentage=100; s.render.film_transparent=True; s.render.image_settings.file_format='PNG'; s.render.image_settings.color_mode='RGBA'
views=[(az,el) for el in [0,20,45] for az in range(0,360,60)]
views += [(90,0),(270,0),(45,20),(135,20),(225,20),(315,20),(0,90)]; views.remove((60,45))
if fixed:
    views=fixed['views'];cam.data.ortho_scale=fixed['ortho_scale']
for i,(az,el) in enumerate(views):
 a,e=map(math.radians,(az,el)); cam.location=center+radius*Vector((math.cos(a)*math.cos(e),math.sin(a)*math.cos(e),math.sin(e))); cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler(); s.render.filepath=str((out/f'{i:02d}.png').resolve()); bpy.ops.render.render(write_still=True)
(out/'cameras.json').write_text(json.dumps({'views':views,'center':list(center),'radius':radius,'ortho_scale':cam.data.ortho_scale}))
