"""Blender preprocessing for reviewed, static GLB or OBJ training sources.
Normalized common camera/voxel frame; coarse surface/closed-volume approximation."""
import bpy,sys,json,math
from pathlib import Path
from mathutils import Vector,Matrix
from mathutils.bvhtree import BVHTree
import numpy as np
args=sys.argv[sys.argv.index('--')+1:]
source,folder,axis=Path(args[0]),Path(args[1]),args[2]
bpy.ops.wm.read_factory_settings(use_empty=True)
if source.suffix.lower()=='.glb':
    bpy.ops.import_scene.gltf(filepath=str(source.resolve()))
elif source.suffix.lower()=='.obj':
    # Standard OBJ import axes; a reviewer must confirm the resulting Z-up frame and front.
    bpy.ops.wm.obj_import(filepath=str(source.resolve()),forward_axis='NEGATIVE_Z',up_axis='Y')
else:raise ValueError('Unsupported source format')
s=bpy.context.scene
objects=[o for o in s.objects if o.type=='MESH' and not o.hide_render]
if not objects:raise ValueError('No vehicle meshes')
if any(o.type=='ARMATURE' for o in s.objects) or any(o.animation_data for o in objects):raise ValueError('Animated source requires static preparation')
if axis=='AUTO':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from cs_scan_orientation import estimate_frame
    from cs_blender_foreground import isolate
    objects,foreground_audit=isolate(objects)
    bpy.context.view_layer.update()
    # The source axis convention is not assumed to be the final upright frame.
    samples=[]
    deps=bpy.context.evaluated_depsgraph_get()
    for o in objects:
        ev=o.evaluated_get(deps);m=ev.to_mesh()
        try:
            step=max(1,len(m.vertices)//50000)
            samples.extend(tuple(ev.matrix_world@v.co) for i,v in enumerate(m.vertices) if i%step==0)
        finally:ev.to_mesh_clear()
    rotation,orientation_audit=estimate_frame(samples)
    rot=Matrix(rotation.tolist()).to_4x4()
    print('CS_ORIENTATION: '+json.dumps(orientation_audit),flush=True)
else:
    orientation_audit={'method':'reviewed_axis'}
    foreground_audit={'method':'reviewed_source'}
    rot=Matrix.Rotation({'+X':0,'+Y':-math.pi/2,'-X':math.pi,'-Y':math.pi/2}[axis],4,'Z')
world={o.name:o.matrix_world.copy() for o in objects}
for o in objects:o.parent=None;o.matrix_world=rot@world[o.name]
bpy.context.view_layer.update()
# Bounding-box corners of rotated meshes overestimate actual geometry.
# Calculate actual evaluated vertex extrema with bounded memory.
lo=Vector((float('inf'),)*3);hi=Vector((float('-inf'),)*3)
deps=bpy.context.evaluated_depsgraph_get()
for o in objects:
    ev=o.evaluated_get(deps);m=ev.to_mesh()
    try:
        for v in m.vertices:
            p=ev.matrix_world@v.co
            for i in range(3):
                lo[i]=min(lo[i],p[i]);hi[i]=max(hi[i],p[i])
    finally:ev.to_mesh_clear()
span=max(hi-lo)
if not math.isfinite(span) or span<=0:raise ValueError('Invalid geometry extent')
# Same normalized grid and camera frame as procedural corpus.
factor=.82/span;center=(lo+hi)/2
transform=Matrix.Scale(factor,4)@Matrix.Translation(-center)
for o in objects:o.matrix_world=transform@o.matrix_world
bpy.context.view_layer.update()
# Use evaluated triangles, not raw pre-modifier geometry.
verts=[];faces=[]
deps=bpy.context.evaluated_depsgraph_get()
for o in objects:
    ev=o.evaluated_get(deps);m=ev.to_mesh()
    try:
        m.calc_loop_triangles();offset=len(verts)
        verts.extend(tuple(ev.matrix_world@v.co) for v in m.vertices)
        faces.extend(tuple(offset+i for i in t.vertices) for t in m.loop_triangles)
    finally:ev.to_mesh_clear()
if not faces:raise ValueError('No evaluated triangles')
tree=BVHTree.FromPolygons(verts,faces,all_triangles=True)
q=np.linspace(-.5,.5,32);vox=np.zeros((32,32,32),np.uint8)
# Sample distance to actual surfaces, then fill balanced ray intersections along X.
# Open/nonmanifold surfaces may be ambiguous: do not claim exact solid occupancy.
for j,y in enumerate(q):
    for k,z in enumerate(q):
        hits=[];start=Vector((-.55,float(y)+1e-6,float(z)+2e-6))
        for _ in range(256):
            pos,normal,idx,dist=tree.ray_cast(start,Vector((1,0,0)),1.2)
            if pos is None or pos.x>.55:break
            hits.append(pos.x);start=pos+Vector((1e-5,0,0))
        if len(hits)%2==0 and len(hits)<256:
            for a,b in zip(hits[::2],hits[1::2]):vox[:,j,k]|=((q>=a)&(q<=b))
        for i,x in enumerate(q):
            _,_,_,dist=tree.find_nearest(Vector((float(x),float(y),float(z))),.5/31)
            if dist is not None:vox[i,j,k]=1
if not 0<vox.sum()<vox.size:raise ValueError('Empty or solid occupancy')
np.save(folder/'occupancy.npy',vox,allow_pickle=False)
# Fixed camera target: centered 1.12 cube, 24 ordered views.
views=[(az,el) for el in [0,20,45] for az in range(0,360,60)]
views += [(90,0),(270,0),(45,20),(135,20),(225,20),(315,20),(0,90)];views.remove((60,45))
(folder/'fixed-cameras.json').write_text(json.dumps({'views':views,'center':[0,0,0],'radius':2,'ortho_scale':1.12}),encoding='utf-8')
(folder/'geometry-audit.json').write_text(json.dumps({'normalized_span':.82,'occupancy_resolution':32,'triangles':len(faces),'annotation':'approximate surface plus balanced parity fill; not exact solid ground truth','front_axis_input':axis,'heading_verified':axis!='AUTO','orientation_method':'multi_axis_pca' if axis=='AUTO' else 'reviewed_axis','orientation_audit':orientation_audit,'foreground_audit':foreground_audit},indent=2),encoding='utf-8')
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(folder/'normalized.blend'))
