import bpy,sys,os
from pathlib import Path
meshes=[o for o in bpy.context.scene.objects if o.type=='MESH' and not o.hide_render]
ratio=float(os.environ.get('CS_DECIMATE','1'))
if not 0<ratio<=1: raise ValueError('Bad decimation ratio')
if ratio<1:
    for o in meshes:
        # Keep small details and wheel geometry intact; only simplify body-only meshes.
        if len(o.data.polygons)>10000 and {m.name for m in o.data.materials if m}=={'CS_BodyPaint'}:
            mod=o.modifiers.new('CS_CandidateDecimation','DECIMATE'); mod.ratio=ratio
bpy.ops.object.select_all(action='DESELECT')
for o in meshes:
    o.select_set(True)
    parent=o.parent
    while parent:
        parent.select_set(True); parent=parent.parent
bpy.ops.export_scene.gltf(filepath=str(Path(sys.argv[sys.argv.index('--')+1]).resolve()),export_format='GLB',use_selection=True,export_yup=True,export_apply=True)
