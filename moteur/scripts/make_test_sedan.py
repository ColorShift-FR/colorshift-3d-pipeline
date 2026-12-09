"""Original dimensional sedan fixture, NOT a BMW replica. No external geometry or logos."""
import bpy, math, sys
from pathlib import Path
from mathutils import Vector
from math import sin,cos,pi
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.unit_settings.system='METRIC'; s.unit_settings.scale_length=1
s['CS_BodyWidthMeters']=1.903
def mat(name,color,metal=0,rough=.4):
 m=bpy.data.materials.new('CS_'+name); m.use_nodes=True
 p=m.node_tree.nodes.get('Principled BSDF'); p.inputs['Base Color'].default_value=(*color,1);p.inputs['Metallic'].default_value=metal;p.inputs['Roughness'].default_value=rough
 return m
paint=mat('BodyPaint',(.65,.65,.65),.4); rim=mat('RimPaint',(.27,.29,.31),.8); glass=mat('Glass',(.025,.045,.06),.25,.18); tire=mat('Tire',(.025,.025,.025),0,.8); trim=mat('Trim',(.04,.04,.04),.2); chrome=mat('Chrome',(.6,.65,.7),.9); lights=mat('Lights',(.72,.12,.08),.1); interior=mat('Interior',(.08,.07,.07))
def mesh(name,verts,faces,m):
 d=bpy.data.meshes.new(name);d.from_pydata(verts,[],faces);d.update();o=bpy.data.objects.new(name,d);s.collection.objects.link(o);o.data.materials.append(m);return o
def loft(name,rings,m):
 # x, width, lower z, shoulder z, upper z; eight-point symmetric cross-section
 v=[]
 for x,w,z0,zs,zt in rings:
  bevel_z=z0+min(.09,max(0.,(zs-z0)*.5))
  v += [(x,-w*.84,z0),(x,-w,bevel_z),(x,-w,zs),(x,-w*.76,zt),(x,w*.76,zt),(x,w,zs),(x,w,bevel_z),(x,w*.84,z0)]
 n=len(rings);f=[tuple(reversed(range(8))),tuple(range((n-1)*8,n*8))]
 for j in range(n-1):
  for k in range(8):f.append((j*8+k,j*8+(k+1)%8,(j+1)*8+(k+1)%8,(j+1)*8+k))
 o=mesh(name,v,f,m)
 # recalculation of normals and a small bevel
 bpy.context.view_layer.objects.active=o;o.select_set(True);bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.mesh.normals_make_consistent(inside=False);bpy.ops.object.mode_set(mode='OBJECT');o.select_set(False)
 return o
def box(name,loc,dimensions,m,bevel=.02):
 bpy.ops.mesh.primitive_cube_add(size=1,location=loc);o=bpy.context.object;o.name=name;o.dimensions=dimensions;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);o.data.materials.append(m)
 if bevel:mod=o.modifiers.new('rounded','BEVEL');mod.width=bevel;mod.segments=2
 return o
def cyl(name,loc,r,depth,m=None):
 bpy.ops.mesh.primitive_cylinder_add(vertices=48,radius=r,depth=depth,location=loc,rotation=(pi/2,0,0));o=bpy.context.object;o.name=name
 if m:o.data.materials.append(m)
 return o
body=loft('Sedan shell', [(-2.397,.78,.28,.67,.80),(-2.25,.89,.24,.77,.89),(-1.65,.9515,.21,.78,.94),(-.8,.93,.21,.8,.99),(.5,.91,.21,.79,.99),(1.4285,.9515,.22,.73,.92),(2.20,.87,.24,.67,.81),(2.397,.79,.29,.63,.74)],paint)
# Cut wheel wells out of the solid shell.
for x in [-1.4285,1.4285]:
 cutter=cyl('well cutter',(x,0,.35),.39,2.1)
 mod=body.modifiers.new('wheel openings','BOOLEAN');mod.operation='DIFFERENCE';mod.object=cutter
 bpy.context.view_layer.objects.active=body;bpy.ops.object.modifier_apply(modifier=mod.name);bpy.data.objects.remove(cutter,do_unlink=True)
b=body.modifiers.new('panel edge','BEVEL');b.width=.012;b.segments=2
loft('Cabin glazing',[(-1.38,.73,.91,1.0,1.01),(-.83,.77,.94,1.27,1.37),(-.40,.75,.96,1.34,1.40),(.50,.73,.96,1.33,1.40),(1.08,.72,.92,1.0,1.01)],glass)
loft('Roof',[(-.85,.65,1.34,1.35,1.36),(-.4,.70,1.36,1.41,1.433),(.46,.69,1.36,1.41,1.433),(.64,.62,1.35,1.36,1.38)],paint)
box('Interior bench',(0,0,.91),(.9,1.05,.10),interior)
for x in [-.82,.4]:
 for side in [-1,1]:
  o=box('Pillar',(x,side*.72,1.13),(.045,.045,.34),paint)
for y in [-.60,.60]:
 box('Front lights',(2.30,y,.68),(.13,.41,.13),lights)
 box('Rear lights',(-2.31,y,.72),(.13,.41,.11),lights)
for y in [-.25,.25]:
 box('Front air intake',(2.369,y,.53),(.035,.37,.37),trim,.025)
for i in range(6):
 box('Grille insert',(2.39,0,.39+i*.058),(.012,.69,.012),chrome,.002)
for side in [-1,1]:
 for x in [-.45,.65]:
  box('Handle',(x,side*.915,.78),(.19,.035,.035),chrome,.007)
for suffix,x,side in [('FL',1.4285,1),('FR',1.4285,-1),('RL',-1.4285,1),('RR',-1.4285,-1)]:
 pivot=bpy.data.objects.new('CS_Wheel_'+suffix,None);s.collection.objects.link(pivot);pivot.location=(x,side*.79,.35)
 def parent(o):
  bpy.context.view_layer.update();world=o.matrix_world.copy();o.parent=pivot;o.matrix_world=world;bpy.context.view_layer.update()
 parent(cyl('Tire',(x,side*.79,.35),.35,.28,tire))
 parent(cyl('Rim',(x,side*.938,.35),.25,.012,rim))
 for j in range(10):
  a=j*2*pi/10
  o=box('Spoke',(x+.13*cos(a),side*.946,.35+.13*sin(a)),(.22,.012,.024),chrome,.004);o.rotation_euler.y=-a;parent(o)
 parent(cyl('Hub',(x,side*.948,.35),.07,.02,trim))
out=Path(sys.argv[sys.argv.index('--')+1]).resolve();out.parent.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out))
