"""Blender device selection. Explicit OPTIX/CUDA requests fail rather than silently fall back."""
import os

def configure_cycles(scene):
    import bpy
    requested=os.environ.get('CS_DEVICE','CPU').upper()
    if requested not in {'CPU','AUTO','OPTIX','CUDA'}:
        raise ValueError('CS_DEVICE must be CPU, AUTO, OPTIX or CUDA')
    scene.cycles.device='CPU'
    if requested=='CPU':
        print('CS_DEVICE: CPU',flush=True)
        return 'CPU'
    prefs=bpy.context.preferences.addons['cycles'].preferences
    failures=[]
    for backend in (('OPTIX','CUDA') if requested=='AUTO' else (requested,)):
        try:
            prefs.compute_device_type=backend
            prefs.refresh_devices()
            devices=[d for d in prefs.devices if d.type==backend]
            if not devices:
                raise RuntimeError('No compatible device')
            for d in prefs.devices:
                d.use=d.type==backend
            scene.cycles.device='GPU'
            print('CS_DEVICE: '+backend+' / '+', '.join(d.name for d in devices),flush=True)
            return backend
        except Exception as exc:
            failures.append(backend+': '+str(exc))
    raise RuntimeError('No requested GPU: '+'; '.join(failures)+'; set CS_DEVICE=CPU explicitly if needed')
