"""Blender-only foreground extraction on imported in-memory mesh objects."""
import numpy as np
import bmesh
from cs_scan_foreground import choose_foreground,vertex_inside

def arrays(obj):
    m=obj.data
    coords=np.empty(len(m.vertices)*3,dtype=np.float32)
    m.vertices.foreach_get('co',coords)
    coords=coords.reshape(-1,3)
    mat=np.array(obj.matrix_world,dtype=np.float64)
    points=coords@mat[:3,:3].T+mat[:3,3]
    m.calc_loop_triangles()
    faces=np.empty(len(m.loop_triangles)*3,dtype=np.int32)
    m.loop_triangles.foreach_get('vertices',faces)
    return points,faces.reshape(-1,3)

def isolate(objects):
    import bpy
    import json
    chunks=[];tris=[];offset=0
    for o in objects:
        p,t=arrays(o)
        chunks.append(p);tris.append(t+offset);offset+=len(p)
    points=np.concatenate(chunks);triangles=np.concatenate(tris)
    crop,audit=choose_foreground(points,triangles)
    if crop is None:
        print('CS_FOREGROUND: '+json.dumps(audit),flush=True)
        return objects,audit
    # Delete polygons on an in-memory mesh copy only; preserve material slots,
    # UVs and vertex attributes on retained faces. Do not edit the source OBJ.
    kept=[]
    for o,p in zip(objects,chunks):
        m=o.data.copy();o.data=m
        bm=bmesh.new()
        try:
            bm.from_mesh(m);bm.verts.ensure_lookup_table()
            inside=vertex_inside(p,crop)
            ground=crop['ground']
            mat=o.matrix_world
            remove=[]
            for face in bm.faces:
                if not all(inside[v.index] for v in face.verts):
                    remove.append(face);continue
                xyz=[mat@v.co for v in face.verts]
                if all(abs(v.z-ground)<=.065 for v in xyz):
                    n=(xyz[1]-xyz[0]).cross(xyz[2]-xyz[0])
                    if n.length<1e-12 or abs(n.z)>=.91*n.length:remove.append(face)
            bmesh.ops.delete(bm,geom=remove,context='FACES_ONLY')
            loose=[v for v in bm.verts if not v.link_faces]
            if loose:bmesh.ops.delete(bm,geom=loose,context='VERTS')
            bm.to_mesh(m);m.update()
        finally:bm.free()
        if len(m.polygons):kept.append(o)
        else:bpy.data.objects.remove(o,do_unlink=True)
    if not kept:raise ValueError('No reliable foreground vehicle')
    audit['vertices_before']=int(len(points))
    audit['vertices_after']=sum(len(o.data.vertices) for o in kept)
    audit['faces_after']=sum(len(o.data.polygons) for o in kept)
    if audit['vertices_after']<100:raise ValueError('No reliable foreground vehicle')
    print('CS_FOREGROUND: '+json.dumps(audit),flush=True)
    return kept,audit
