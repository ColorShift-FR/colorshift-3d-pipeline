"""Two separate processes so image-generation VRAM is released before 3D inference."""
import sys,json,types
from pathlib import Path
def photo(name,out,seed):
    import torch
    from diffusers import StableDiffusionXLPipeline
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    print('GPU:',torch.cuda.get_device_name(0),flush=True)
    print('Chargement SDXL (poids fp16, offload CPU).',flush=True)
    pipe=StableDiffusionXLPipeline.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0',torch_dtype=torch.float16,variant='fp16',use_safetensors=True)
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_slicing()
    prompt=f'Studio automotive product photograph of one {name}, exact production model and generation, neutral silver body, stock factory wheels, full vehicle visible, front three-quarter view, slightly elevated camera, isolated on plain light gray background, no ground shadow, no text, realistic proportions, sharp detailed headlights and body panels'
    negative='cropped, multiple vehicles, duplicate wheels, extra wheels, distorted body, concept car, tuning, collage, text, watermark, busy background'
    def progress(_pipe,step,_t,kw):
        print(f'IA Photo : {int((step+1)*100/30)} %',flush=True);return kw
    image=pipe(prompt=prompt,negative_prompt=negative,width=768,height=768,num_inference_steps=30,guidance_scale=6.5,generator=torch.Generator(device='cpu').manual_seed(seed),callback_on_step_end=progress).images[0]
    image.save(out/'photo.png')
def mesh(engine,out):
    import torch,numpy as np
    from PIL import Image
    from skimage.measure import marching_cubes
    import rembg
    from huggingface_hub import hf_hub_download
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    # Upstream helper expects torchmcubes vertices in z,y,x order and reverses them.
    # Use skimage CPU extraction instead of a native CUDA extension; neural inference stays on GPU.
    def mc(level,iso):
        v,f,_,_=marching_cubes(level.detach().float().cpu().numpy(),level=iso,gradient_direction='ascent')
        return torch.from_numpy(v[:,::-1].copy()).float(),torch.from_numpy(f.copy()).long()
    shim=types.ModuleType('torchmcubes');shim.marching_cubes=mc;sys.modules['torchmcubes']=shim
    sys.path.insert(0,str(engine))
    from tsr.system import TSR
    from tsr.utils import remove_background,resize_foreground
    print('IA 3D : chargement des poids TripoSR.',flush=True)
    model=TSR.from_pretrained('stabilityai/TripoSR',config_name='config.yaml',weight_name='model.ckpt')
    model.renderer.set_chunk_size(4096)
    model.eval().to('cuda:0')
    print('IA 3D : detourage.',flush=True)
    im=remove_background(Image.open(out/'photo.png').convert('RGB'),rembg.new_session('u2net'))
    im=resize_foreground(im,0.85);im.save(out/'photo-detouree.png')
    a=np.asarray(im).astype(np.float32)/255
    rgb=Image.fromarray(((a[:,:,:3]*a[:,:,3:4]+.5*(1-a[:,:,3:4]))*255).astype(np.uint8))
    rgb.save(out/'input-3d.png')
    print('IA 3D : inference neurale.',flush=True)
    with torch.inference_mode():
        scene=model([rgb],device='cuda:0')
        print('IA 3D : extraction du maillage.',flush=True)
        generated=model.extract_mesh(scene,True,resolution=192)[0]
    if len(generated.faces)==0:raise ValueError('Empty generated mesh')
    # Upstream reconstruction frame is Z-up. glTF uses Y-up.
    import trimesh
    generated.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
    generated.export(out/'draft.glb')
    (out/'mesh-info.json').write_text(json.dumps({'triangles':len(generated.faces),'vertex_count':len(generated.vertices),'scale':'UNVERIFIED','semantic_parts':'UNVERIFIED'},indent=2),encoding='utf-8')
    print('IA 3D : maillage exporte.',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='photo':photo(sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]))
    elif sys.argv[1]=='mesh':mesh(Path(sys.argv[2]),Path(sys.argv[3]))
    else:raise ValueError('Unknown generation stage')
