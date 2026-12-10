"""Offline gallery of actual network outputs, with an interactive diagnostic mesh."""
import base64,datetime,html,io,json,webbrowser
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from skimage.measure import marching_cubes
from cs_v4_models import all_views,VIEWS20,MAX_REFS
from cs_v4_quality import check_consistency
from generate_vehicle import export_glb
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'local'/'apprentissage'
STYLE="""*{box-sizing:border-box}body{margin:0;background:#101319;color:#e9edf4;font:15px system-ui,sans-serif}main{max-width:1280px;margin:auto;padding:28px}h1{font-size:28px;margin:0}h2{font-size:18px;margin:26px 0 12px}.muted{color:#a7afbf}.status{border:1px solid #48536a;background:#202632;padding:16px;border-radius:12px;margin:16px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(138px,1fr));gap:10px}.refs{grid-template-columns:repeat(auto-fit,minmax(160px,1fr));max-width:1040px}figure{margin:0;background:#20252f;border-radius:9px;overflow:hidden}figure img{display:block;width:100%;aspect-ratio:1;object-fit:contain;background:#313743}figcaption{padding:9px;font-size:12px;overflow-wrap:anywhere}a{color:#a9c7ff}canvas{width:100%;max-width:850px;display:block;background:#191e27;border-radius:12px;touch-action:none}button{padding:8px 14px;background:#283344;color:white;border:1px solid #58667d;border-radius:7px;cursor:pointer}p{line-height:1.55}"""
JS="""const cv=document.getElementById('mesh');if(cv){const ctx=cv.getContext('2d'),d=JSON.parse(document.getElementById('geometry').textContent);let yaw=.8,pitch=.35,down=false,px=0,py=0;function draw(){const w=cv.width,h=cv.height;ctx.clearRect(0,0,w,h);const c=Math.cos(yaw),s=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),k=Math.min(w,h)*.79;const v=d.v.map(([x,y,z])=>{const a=c*x-s*y,b=s*x+c*y;return [a,b*sp+z*cp,b*cp-z*sp]});const f=d.f.map(i=>{const a=v[i[0]],b=v[i[1]],c=v[i[2]],u=b.map((x,j)=>x-a[j]),t=c.map((x,j)=>x-a[j]),n=[u[1]*t[2]-u[2]*t[1],u[2]*t[0]-u[0]*t[2],u[0]*t[1]-u[1]*t[0]];return {p:[a,b,c],z:(a[2]+b[2]+c[2])/3,shade:Math.abs((n[0]*.25+n[1]*.45+n[2]*.86)/(Math.hypot(...n)||1))}}).sort((a,b)=>a.z-b.z);for(const q of f){const c=Math.round(75+128*q.shade);ctx.fillStyle='rgb('+c+','+(c+12)+','+(c+23)+')';ctx.beginPath();q.p.forEach((p,i)=>{const x=w/2+p[0]*k,y=h/2-p[1]*k;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.closePath();ctx.fill()}}cv.addEventListener('pointerdown',e=>{down=true;px=e.clientX;py=e.clientY;cv.setPointerCapture(e.pointerId)});cv.addEventListener('pointermove',e=>{if(!down)return;yaw+=(e.clientX-px)*.012;pitch=Math.max(-1.3,Math.min(1.3,pitch+(e.clientY-py)*.012));px=e.clientX;py=e.clientY;requestAnimationFrame(draw)});cv.addEventListener('pointerup',()=>down=false);cv.addEventListener('pointercancel',()=>down=false);draw()}let auto=true;const toggle=document.getElementById('toggle');toggle.onclick=()=>{auto=!auto;toggle.textContent=auto?'Suspendre actualisation':'Reprendre actualisation'};setInterval(()=>{if(auto&&!document.hidden)location.reload()},30000);"""
def esc(x):return html.escape(str(x),quote=True)
def write_atomic(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(text,encoding='utf-8');tmp.replace(path)
def page(body):
    return '<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ColorShift | Entraînement</title><style>'+STYLE+'</style></head><body><main><h1>ColorShift — atelier des IA</h1><p class="muted">Aperçu local · aucun fichier envoyé à GitHub · résultats expérimentaux</p><button id="toggle">Suspendre actualisation</button> <button onclick="location.reload()">Actualiser maintenant</button> <p><a href="reference-pilot.html">Ouvrir le test IA des 15 références</a></p>'+body+'</main><script>'+JS+'</script></body></html>'
def init_preview(out=OUT,open_browser=True):
    out.mkdir(parents=True,exist_ok=True);p=out/'index.html'
    if not p.is_file():write_atomic(p,page('<div class="status">Collecte et initialisation. Les créations apparaîtront après les premières étapes Photo.</div>'))
    if open_browser:
        try:webbrowser.open(p.resolve().as_uri())
        except Exception:pass
    print('Atelier visuel local : '+str(p.resolve()),flush=True)
def tensor_image(t):
    x=((t.detach().cpu().float()+1)/2).clamp(0,1)
    if x.shape[0]==4:
        a=x[3:4];x=torch.cat([torch.where(a>1e-4,x[:3]/a.clamp_min(1e-4),torch.zeros_like(x[:3])).clamp(0,1),a],0)
    return Image.fromarray((x.permute(1,2,0).numpy()*255).round().astype(np.uint8))
def figure(im,label):
    stream=io.BytesIO();im.save(stream,format='PNG');uri=base64.b64encode(stream.getvalue()).decode('ascii')
    return '<figure><img alt="" src="data:image/png;base64,'+uri+'"><figcaption>'+label+'</figcaption></figure>'
def surface(vox):
    if vox.shape!=(32,32,32) or not np.isfinite(vox).all() or not vox.min()<.5<vox.max():return None
    v,f,_,_=marching_cubes(np.pad(vox,1),level=.5,gradient_direction='descent')
    return (v-1)/(vox.shape[0]-1)-.5,f
@torch.inference_mode()
def publish_preview(photo,mesh,refs,poses,title,status,meta=None,out=OUT,view_fn=all_views,heldout=None,photo_gate=None,hr_example=None,camera_views=VIEWS20):
    if refs.ndim!=5 or len(refs)!=1 or not 1<=refs.shape[1]<=MAX_REFS:raise ValueError('Preview reference limit')
    prevp,prevm=photo.training,mesh.training if mesh is not None else False
    photo.eval()
    if mesh is not None:mesh.eval()
    try:
        batch=view_fn(photo,refs,poses);views=batch[0].cpu()
        allowed=mesh is not None and (photo_gate is None or photo_gate(views)['passed'])
        vox=mesh(batch).sigmoid()[0].cpu().numpy() if allowed else None
        if not torch.isfinite(views).all():raise ValueError('Nonfinite photo output')
        meta=meta or [];out.mkdir(parents=True,exist_ok=True)
        stamp=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
        ref_fig=[]
        for i,t in enumerate(refs[0]):
            label=f'Référence {i+1} · entrée du réseau'
            if i<len(meta):
                r=meta[i];label+=' · '+esc(r.get('author',''))+' · '+esc(r.get('license',''))
                src=str(r.get('source_page',''))
                if src.startswith('https://commons.wikimedia.org/'):label+=' · <a href="'+esc(src)+'">Source</a>'
            ref_fig.append(figure(tensor_image(t),label))
        figs=[figure(tensor_image(t),f'{i+1:02d} · az {az}° / él {el}°') for i,(t,(az,el)) in enumerate(zip(views,camera_views))]
        body='<div class="status"><strong>'+esc(title)+'</strong><p>'+esc(status)+'</p><p class="muted">Dernière création : '+esc(stamp)+'</p></div><h2>1. Références utilisées ('+str(len(ref_fig))+' / 5)</h2><div class="grid refs">'+''.join(ref_fig)+'</div><h2>2. IA Photo — '+str(len(camera_views))+' vues réellement générées</h2><div class="grid">'+''.join(figs)+'</div><h2>3. IA 3D — reconstruction des '+str(len(camera_views))+' vues</h2>'
        if hr_example is not None:
            tmp=out/'photo-2k.tmp';tensor_image(hr_example).save(tmp,format='PNG');tmp.replace(out/'photo-2k.png')
            body=body.replace('<h2>3. IA 3D', '<h2>Exemple Photo 2K — vue 01</h2><p><a href="photo-2k.png">Ouvrir la sortie 2048 × 2048</a> (expérimentale, raffinements appris)</p><h2>3. IA 3D')
        else:(out/'photo-2k.png').unlink(missing_ok=True)
        if heldout is not None:body+='<h2>Photo cible exclue des entrées (exercice de comparaison)</h2><div class="grid refs">'+figure(tensor_image(heldout),'Cible réelle ou procédurale selon exercice ; pose réelle inconnue')+'</div>'
        result=surface(vox) if vox is not None else None
        if not allowed:body+='<div class="status">IA 3D non exécutée : poids indisponibles ou contrôle Photo insuffisant.</div>'
        elif result is None:body+='<div class="status">Aucune surface exploitable au seuil de 0,5. Pas de modèle inventé pour remplacer la sortie.</div>'
        else:
            verts,faces=result
            temp=out/'brouillon.tmp';export_glb(temp,verts,faces);temp.replace(out/'brouillon.glb')
            geometry=json.dumps({'v':verts.round(5).tolist(),'f':faces.tolist()},separators=(',',':'),allow_nan=False)
            check=check_consistency(vox,views.numpy(),camera_views=camera_views)
            body+='<p>Brouillon non qualifié : '+str(len(faces))+' triangles. Cohérence interne : '+f"{check['mean_iou']*100:.1f} % en moyenne"+'. Ce score ne mesure pas la fidélité réelle. Contrôle : '+('passé' if check['passed'] else 'rejeté')+'.</p><p><a href="brouillon.glb" download>Enregistrer le GLB de diagnostic</a> · Faire glisser pour tourner.</p><canvas id="mesh" width="850" height="490" aria-label="Surface reconstruite"></canvas><script type="application/json" id="geometry">'+geometry+'</script>'
        body+='<p class="muted">Angles de sortie demandés au réseau. Les angles des photographies en ligne et les surfaces cachées ne sont pas certifiés. Les références d’une génération peuvent provenir de véhicules distincts. Aucune qualification commerciale.</p>'
        write_atomic(out/'index.html',page(body))
        if result is None:(out/'brouillon.glb').unlink(missing_ok=True)
        print('Apercu Photo + 3D actualise : '+str(out/'index.html'),flush=True)
    finally:
        photo.train(prevp)
        if mesh is not None:mesh.train(prevm)
