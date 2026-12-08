import os,sys
from pathlib import Path
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cycles_device import configure_cycles
s=bpy.context.scene
s.render.engine='CYCLES'
backend=configure_cycles(s)
print('Blender',bpy.app.version_string,'backend',backend,flush=True)
