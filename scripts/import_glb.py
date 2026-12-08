import bpy,sys
from pathlib import Path
p=Path(sys.argv[sys.argv.index('--')+1]).resolve()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(p))
bpy.ops.wm.save_as_mainfile(filepath=str(p.with_suffix('.blend')))
