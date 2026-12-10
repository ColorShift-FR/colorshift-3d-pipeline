"""Original procedural vehicle-like training examples. No external files or learned weights."""
import argparse,hashlib,json,math,os
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from cs_models import VIEWS,GRID_SIZE
ROOT=Path(__file__).resolve().parents[1]
VERSION=1
FAMILIES=('berline','compacte','suv','coupe','utilitaire','break')
PALETTE=np.array([[0,0,0],[160,164,168],[45,62,76],[31,31,34],[100,103,109],[220,222,215],[154,35,32]],dtype=np.float32)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def geometry(family,seed,grid_size=GRID_SIZE,rich=False):
    r=np.random.default_rng(seed)
    q=np.linspace(-.5,.5,grid_size,dtype=np.float32);x,y,z=np.meshgrid(q,q,q,indexing='ij')
    length=r.uniform(.70,.86);width=length*r.uniform(.38,.47)
    height=length*({'coupe':.27,'berline':.32,'compacte':.36,'suv':.43,'utilitaire':.48,'break':.36}[family])*r.uniform(.94,1.06)
    if rich:
        scale=r.uniform(.90,1.04);length*=scale;width*=r.uniform(.89,1.07)*scale;height*=r.uniform(.88,1.11)*scale
    bottom=-height/2;radius=height*r.uniform(.20,.26);wheel_x=length*r.uniform(.29,.34);wheel_y=width*.43
    lab=np.zeros(x.shape,np.uint8)
    def box(cx,cy,cz,rx,ry,rz,p=6):
        return (abs((x-cx)/rx)**p+abs((y-cy)/ry)**p+abs((z-cz)/rz)**p)<=1
    body_h=height*.34;body_z=bottom+height*.43
    body=box(0,0,body_z,length/2,width/2,body_h)
    lab[body]=1
    cabin_len=length*({'coupe':.49,'berline':.55,'compacte':.65,'suv':.68,'utilitaire':.76,'break':.73}[family])
    if rich:cabin_len*=r.uniform(.86,1.10)
    cabin_x=-length*(.035 if family=='utilitaire' else .06)
    if rich:cabin_x+=length*r.uniform(-.035,.035)
    cabin=box(cabin_x,0,bottom+height*.72,cabin_len/2,width*.42,height*.28,4)
    lab[cabin]=2
    roof=box(cabin_x,0,bottom+height*.91,cabin_len*.36,width*.36,height*.09,5)
    lab[roof]=1
    for axle in (-wheel_x,wheel_x):
        for side in (-1,1):
            cy=side*wheel_y;cz=bottom+radius
            radial=(x-axle)**2+(z-cz)**2
            well=(radial<(radius*1.12)**2)&(abs(y-cy)<width*.18)
            lab[well]=0
            tire=(radial<=radius**2)&(abs(y-cy)<width*.115)
            lab[tire]=3
            rim=(radial<=(radius*.63)**2)&(abs(y-cy)<width*.125)
            lab[rim]=4
    for side in (-1,1):
        lab[box(length*.46,side*width*.29,body_z+body_h*.32,length*.045,width*.16,height*.10,4)]=5
        lab[box(-length*.46,side*width*.29,body_z+body_h*.30,length*.045,width*.15,height*.09,4)]=6
    if rich:
        # Original procedural details. These are fictitious designs, not scans.
        for side in (-1,1):
            mirror_x=cabin_x+cabin_len*.40
            lab[box(mirror_x,side*width*.55,body_z+body_h*.75,length*.027,width*.095,height*.055,4)]=1
            lab[box(0,side*width*.48,bottom+height*.20,length*.36,width*.035,height*.035,4)]=3
        if r.random()<.30 and family in ('coupe','berline','compacte'):
            lab[box(-length*.43,0,body_z+body_h*.9,length*.04,width*.43,height*.032,4)]=1
            for side in (-1,1):
                lab[box(-length*.43,side*width*.23,body_z+body_h*.74,length*.014,width*.035,height*.11,4)]=1
    return lab
def render(lab,az,el,size=64,palette=None):
    a,e=np.radians([az,el]);normal=np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])
    right=np.array([-np.sin(a),np.cos(a),0.]);up=np.cross(normal,right)
    u=np.linspace(-.56,.56,size,dtype=np.float32)
    depth=np.linspace(.78,-.78,max(72,lab.shape[0]*2),dtype=np.float32)
    found=np.zeros((size,size),dtype=bool);labels=np.zeros((size,size),dtype=np.uint8);d=np.zeros((size,size),dtype=np.float32)
    # Bound ray memory for the high-resolution curriculum. Legacy 32 grids
    # keep the same ray coordinates and nearest-label sampling.
    stride=16 if lab.shape[0]>=128 else size
    for start in range(0,size,stride):
        end=min(start+stride,size);xx,yy=np.meshgrid(u,u[::-1][start:end])
        xyz=normal[:,None,None,None]*depth[None,:,None,None]+right[:,None,None,None]*xx[None,None,:,:]+up[:,None,None,None]*yy[None,None,:,:]
        coords=((xyz+.5)*(lab.shape[0]-1)).astype(np.float32)
        hit=map_coordinates(lab,coords,order=0,mode='constant',cval=0,prefilter=False)
        mask=hit>0;ok=mask.any(axis=0);idx=mask.argmax(axis=0)
        value=np.take_along_axis(hit,idx[None],axis=0)[0];value[~ok]=0
        z=depth[idx];z[~ok]=0
        found[start:end]=ok;labels[start:end]=value;d[start:end]=z
    dy,dx=np.gradient(d);shade=np.clip(.92+dx*3-dy*3,.65,1.15)
    rgba=np.zeros((size,size,4),np.uint8)
    colors=PALETTE if palette is None else palette
    rgba[:,:,:3]=np.clip(colors[labels]*shade[:,:,None],0,255).astype(np.uint8)
    rgba[:,:,3]=found*255
    return Image.fromarray(rgba,'RGBA').resize((128,128),Image.Resampling.BILINEAR)
def build(root,count=60,seed=2026,size=64):
    if count<12:raise ValueError('At least 12 distinct synthetic designs required')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    manifest=root/'dataset.json'
    if manifest.exists():
        from cs_dataset import load_manifest
        data=load_manifest(manifest)
        if data.get('origin')!='COLORSHIFT_SYNTHETIC' or data.get('generator_version')!=VERSION or data.get('seed')!=seed or len(data['samples'])!=count or data.get('render_size')!=size:raise ValueError('Existing corpus differs; choose another folder')
        print('Corpus synthetique existant reutilise.',flush=True);return manifest
    evidence=root/'original-data-provenance.txt'
    evidence.write_text('ColorShift: original mathematical primitives generated by scripts/cs_synthetic.py, no imported vehicle assets, no brands, no real identity. Training use of these original synthetic examples only. Not evidence of real vehicle rights.\n',encoding='utf-8')
    proof=sha(evidence);rows=[]
    for i in range(count):
        family=FAMILIES[i%len(FAMILIES)];ident=f'cs-{family}-{i+1:04d}';folder=root/ident;folder.mkdir(exist_ok=True)
        lab=geometry(family,seed+i);vox=(lab>0).astype(np.uint8)
        if not 0<vox.sum()<vox.size:raise ValueError('Invalid synthetic shape')
        np.save(folder/'occupancy.npy',vox,allow_pickle=False)
        images=[]
        for j,(az,el) in enumerate(VIEWS):
            path=folder/f'{j:02d}.png';render(lab,az,el,size).save(path);images.append(path.relative_to(root).as_posix())
        # Deterministic disjoint designs; never split different views of one design.
        split='validation' if i%10==8 else ('test' if i%10==9 else 'train')
        rows.append(dict(id=ident,name='ColorShift '+family+' '+str(i+1),group=ident,split=split,kind='synthetic',training_rights_reviewed=True,license_proof=evidence.name,license_sha256=proof,views=[list(v) for v in VIEWS],images=images,occupancy=f'{ident}/occupancy.npy'))
        print(f'Corpus {i+1}/{count} : {family}',flush=True)
    save(manifest,dict(schema=1,origin='COLORSHIFT_SYNTHETIC',generator_version=VERSION,seed=seed,render_size=size,samples=rows))
    return manifest
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'source/training/synthetic-v1');p.add_argument('--count',type=int,default=60);p.add_argument('--seed',type=int,default=2026);p.add_argument('--size',type=int,default=64);a=p.parse_args()
    build(a.root,a.count,a.seed,a.size)
