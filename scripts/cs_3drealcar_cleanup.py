"""Permanent automatic or reviewed selection of at most 20 exterior photographs of the user's local 3DRealCar 0-200 batch."""
import argparse,hashlib,json,math,os,re,stat,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from cs_3drealcar_inventory import OUT,save
from cs_cleanup_detector import VehicleDetector,DETECTOR
from collections import Counter

SCAN=re.compile(r'^20\d{2}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}$')
FRAME=re.compile(r'^frame_(\d+)\.(jpg|jpeg|png)$',re.I)
MESHES={'export_refined.obj','textured_output.obj','texture_output.obj','export.obj'}
MAX_KEEP=20
PAGE_SIZE=20
MIN_AUTO_KEEP=8

def ordinary(p):
    try:
        s=p.lstat()
        return not p.is_symlink() and not (getattr(s,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',1024))
    except OSError:return False

def fingerprint(p):
    s=p.stat()
    return [s.st_size,s.st_mtime_ns]

def photo(p):
    try:
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            w,h=im.size
            if min(w,h)<32:return None
            im.thumbnail((320,320),Image.Resampling.LANCZOS)
            gray=np.asarray(im.convert('L'),dtype=np.float32)
            lap=gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]-4*gray[1:-1,1:-1]
            sharp=float(np.var(lap))
            contrast=float(np.percentile(gray,95)-np.percentile(gray,5))
            exposure=float(((gray<12)|(gray>247)).mean())
            # Moderate sharpness preference, penalize clipping and low contrast.
            score=math.log1p(sharp)+.008*contrast-2*exposure
            thumb=np.asarray(im.resize((64,64),Image.Resampling.LANCZOS),dtype=np.int16)
            tiny=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
            bits=(tiny[:,1:]>tiny[:,:-1]).flatten()
            dh=sum(int(v)<<i for i,v in enumerate(bits))
            return dict(size=(w,h),score=score,thumb=thumb,dh=dh,sharpness=sharp,contrast=contrast,exposure=exposure)
    except (OSError,ValueError,Image.DecompressionBombError):return None

def similar(a,b):
    if a['size']!=b['size'] or (a['dh']^b['dh']).bit_count()>4:return False
    diff=np.abs(a['thumb']-b['thumb'])
    return float(diff.mean())<=3.5 and float(np.percentile(diff,95))<=12

def scan_folders(root):
    # Only immediate timestamp directories with a known mesh, no traversal of reparse points.
    for p in sorted(root.iterdir()):
        if not SCAN.fullmatch(p.name) or not ordinary(p) or not p.is_dir():continue
        if not any((p/n).is_file() and ordinary(p/n) and (p/n).stat().st_size>0 for n in MESHES):continue
        yield p

def frames_in(folder):
    result=[]
    for p in folder.iterdir():
        m=FRAME.fullmatch(p.name)
        if m and ordinary(p) and p.is_file():result.append((int(m[1]),p))
    return sorted(result,key=lambda t:(t[0],t[1].name))

def technical_ok(f):
    return f is not None and min(f['size'])>=480 and max(f['size'])>=800 and f['sharpness']>=45 and f['contrast']>=45 and f['exposure']<=.60

def analyse(folder):
    result=[]
    frames=frames_in(folder)
    for i,(number,p) in enumerate(frames,1):
        try:
            sig=fingerprint(p);f=photo(p)
            side=p.with_suffix('.json')
            camera=dict(name=side.name,sig=fingerprint(side)) if side.is_file() and ordinary(side) else None
            if fingerprint(p)!=sig:raise OSError('Modified during analysis')
            result.append(dict(name=p.name,number=number,sig=sig,features=f,technical_ok=technical_ok(f),camera=camera))
        except OSError:
            # Unknown or changing files block deletion until a fresh scan.
            raise
        if i%100==0:print(f'  {i}/{len(frames)} images analysees',flush=True)
    return result

def select_candidates(rows,limit=MAX_KEEP):
    if not 1<=limit<=MAX_KEEP:raise ValueError('Invalid limit')
    candidates=[r for r in rows if r['technical_ok']]
    if not candidates:return []
    candidates.sort(key=lambda r:r['number'])
    # Temporal bins encourage coverage, not calibrated angles. A second pass
    # fills remaining slots using high-quality nonredundant images.
    picked=[]
    bins=np.array_split(np.arange(len(candidates)),min(limit,len(candidates)))
    def distinct(r):
        return not any(similar(r['features'],s['features']) for s in picked)
    for block in bins:
        for i in sorted(block,key=lambda i:candidates[int(i)]['features']['score'],reverse=True):
            r=candidates[int(i)]
            if distinct(r):picked.append(r);break
    for r in sorted(candidates,key=lambda r:r['features']['score'],reverse=True):
        if len(picked)>=limit:break
        if distinct(r):picked.append(r)
    return sorted((r['name'] for r in picked),key=lambda n:int(FRAME.fullmatch(n)[1]))

def verify_scope(root,folder):
    if root.name!='0-200' or not ordinary(root) or not root.is_dir():raise ValueError('Dossier 0-200 requis')
    if not SCAN.fullmatch(folder.name) or not ordinary(folder) or not folder.is_dir() or folder.resolve().parent!=root.resolve():raise ValueError('Dossier scan non autorise')
    if not any((folder/n).is_file() and ordinary(folder/n) and (folder/n).stat().st_size>0 for n in MESHES):raise ValueError('Maillage absent')

def approved_plan(root,folder,rows,selected):
    verify_scope(root,folder)
    if not 1<=len(selected)<=MAX_KEEP:raise ValueError('Selection de 1 a 20 photos requise')
    selected=set(selected)
    lookup={r['name']:r for r in rows}
    if not selected<=lookup.keys():raise ValueError('Selection inconnue')
    if any(not lookup[n]['technical_ok'] for n in selected):raise ValueError('Photo retenue hors seuil technique')
    # No ambiguous frame stem: one JSON may refer to two different image files.
    stems={}
    for r in rows:
        k=Path(r['name']).stem.casefold();stems[k]=stems.get(k,0)+1
    if any(n>1 for n in stems.values()):raise ValueError('Plusieurs fichiers pour un meme numero de photo : dossier non modifie')
    return dict(schema=2,root=str(root.resolve()),scan=folder.name,reviewed=True,
        keep=[{'name':r['name'],'sig':r['sig'],'camera':r['camera']} for r in rows if r['name'] in selected],
        remove=[{'name':r['name'],'sig':r['sig'],'camera':r['camera']} for r in rows if r['name'] not in selected])

def validate_entry(folder,row):
    name=row['name']
    if not FRAME.fullmatch(name) or Path(name).name!=name:raise ValueError('Nom non autorise')
    p=folder/name
    if not ordinary(p) or not p.is_file() or fingerprint(p)!=row['sig']:raise ValueError('Photo modifiee : '+name)
    side=row['camera'];camera=p.with_suffix('.json')
    if side:
        if camera.name!=side['name'] or not ordinary(camera) or not camera.is_file() or fingerprint(camera)!=side['sig']:raise ValueError('JSON modifie : '+name)
    elif camera.exists() or camera.is_symlink():raise ValueError('JSON non verifie : '+name)

def apply(root,data,detector=None):
    manual=data.get('schema')==2 and data.get('reviewed') is True
    auto=data.get('schema')==3 and data.get('automatic') is True and data.get('detector')==DETECTOR and detector is not None
    if not (manual or auto) or str(root.resolve())!=data.get('root'):raise ValueError('Selection non autorisee')
    folder=root/data['scan'];verify_scope(root,folder)
    keep=data['keep'];remove=data['remove']
    if not (MIN_AUTO_KEEP if auto else 1)<=len(keep)<=MAX_KEEP:raise ValueError('Selection hors limite')
    all_rows=keep+remove
    names=[r['name'] for r in all_rows]
    if len(set(names))!=len(names) or set(names)!={p.name for _,p in frames_in(folder)}:raise ValueError('Contenu du dossier modifie ; relancer analyse')
    # Validate the ENTIRE folder before touching anything, including every retained image.
    for r in all_rows:validate_entry(folder,r)
    for r in keep:
        if not technical_ok(photo(folder/r['name'])):raise ValueError('Photo retenue non valide')
    if auto:
        for i in range(0,len(keep),2):
            paths=[folder/r['name'] for r in keep[i:i+2]]
            checks=detector.inspect(paths)
            if len(checks)!=len(paths) or not all(r[0] for r in checks):raise ValueError('Detection de verification non concluante')
    OUT.mkdir(parents=True,exist_ok=True)
    summary=dict(scan=folder.name,photos_kept=len(keep),photos_deleted=0,cameras_deleted=0,bytes_deleted=0,errors=0)
    with (OUT/'suppression-journal.jsonl').open('a',encoding='utf-8') as journal:
        for r in remove:
            p=folder/r['name'];side=r['camera']
            try:
                validate_entry(folder,r)
                p.unlink()
                summary['photos_deleted']+=1;summary['bytes_deleted']+=r['sig'][0]
                journal.write(json.dumps({'scan':folder.name,'file':p.name,'action':'deleted','policy':'automatic_max20' if auto else 'reviewed_max20'})+'\n');journal.flush()
                if side:
                    p.with_suffix('.json').unlink()
                    summary['cameras_deleted']+=1;summary['bytes_deleted']+=side['sig'][0]
                    journal.write(json.dumps({'scan':folder.name,'file':side['name'],'action':'deleted','policy':'automatic_max20' if auto else 'reviewed_max20'})+'\n');journal.flush()
            except (OSError,ValueError):
                summary['errors']+=1
                break
    return summary

def automatic_plan(root,folder,rows,detector):
    """No semantic fallback: if inference fails or too few views qualify, do not delete."""
    verify_scope(root,folder)
    eligible=[r for r in rows if r['technical_ok']]
    rejects=Counter({'technical':len(rows)-len(eligible)})
    for start in range(0,len(eligible),2):
        batch=eligible[start:start+2]
        decisions=detector.inspect([folder/r['name'] for r in batch])
        if len(decisions)!=len(batch):raise ValueError('Resultats de detection incomplets')
        for r,(ok,reason,confidence) in zip(batch,decisions):
            r['semantic_ok']=bool(ok);r['detector_reason']=reason;r['detector_confidence']=float(confidence)
            if not ok:rejects[reason]+=1
        if (start+2)%100==0:print(f'  Detection : {min(start+2,len(eligible))}/{len(eligible)}',flush=True)
    passing=[r for r in eligible if r['semantic_ok']]
    chosen=select_candidates(passing)
    rejects['redundant_or_limit']=len(passing)-len(chosen)
    if len(chosen)<MIN_AUTO_KEEP:
        return None,dict(status='SKIPPED_TOO_FEW_CONFIDENT_VIEWS',photos=len(rows),eligible=len(passing),selected=len(chosen),reasons=dict(rejects))
    plan=approved_plan(root,folder,rows,chosen)
    plan.update(schema=3,reviewed=False,automatic=True,detector=DETECTOR,quality_reasons=dict(rejects))
    return plan,dict(status='READY',photos=len(rows),eligible=len(passing),selected=len(chosen),reasons=dict(rejects))

def purge_rejected(root,folder,rows,report):
    """Delete the whole rejected scan, never a partial or unanalysed scan."""
    import shutil
    verify_scope(root,folder)
    if report.get('status')!='SKIPPED_TOO_FEW_CONFIDENT_VIEWS':
        raise ValueError('Only fully analysed rejected scans may be removed')
    if not rows or len(rows)!=report.get('photos') or report.get('selected',MIN_AUTO_KEEP)>=MIN_AUTO_KEEP:
        raise ValueError('Incomplete rejection evidence')
    if set(r['name'] for r in rows)!={p.name for _,p in frames_in(folder)}:
        raise ValueError('Scan content changed')
    for r in rows:validate_entry(folder,r)
    # Refuse links/reparse points anywhere in a scan before recursively deleting.
    count=0;size=0
    for current,dirs,files in os.walk(folder,followlinks=False):
        for name in dirs+files:
            p=Path(current)/name
            if not ordinary(p):raise ValueError('Linked or inaccessible scan member')
        for name in files:
            p=Path(current)/name
            count+=1;size+=p.stat().st_size
    OUT.mkdir(parents=True,exist_ok=True)
    journal=OUT/'suppression-journal.jsonl'
    with journal.open('a',encoding='utf-8') as f:
        f.write(json.dumps({'scan':folder.name,'action':'purge_rejected_started','reason':'insufficient_confident_views','files':count,'bytes':size})+'\n');f.flush()
    shutil.rmtree(folder)
    with journal.open('a',encoding='utf-8') as f:
        f.write(json.dumps({'scan':folder.name,'action':'purge_rejected_completed','files':count,'bytes':size})+'\n')
    return dict(status='REJECTED_SCAN_DELETED',photos_deleted=len(rows),files_deleted=count,bytes_deleted=size)

def automatic_cleanup(root,folders,allow_delete):
    # Load and verify the detector before any deletion. No network uploads.
    detector=VehicleDetector()
    OUT.mkdir(parents=True,exist_ok=True)
    reports=[]
    for index,folder in enumerate(folders,1):
        if (OUT.parent/'worker.json').exists():
            print('Entrainement detecte : arret du nettoyage.',flush=True);break
        print(f'{index}/{len(folders)} | {folder.name}',flush=True)
        try:
            rows=analyse(folder)
            data,report=automatic_plan(root,folder,rows,detector)
            report['scan']=folder.name
            if data:
                save(OUT/'nettoyage-plan.json',data)
                if allow_delete:
                    report.update(apply(root,data,detector=detector))
                    report['status']='PARTIAL_ERROR' if report['errors'] else 'CLEANED'
            elif allow_delete and report.get('status')=='SKIPPED_TOO_FEW_CONFIDENT_VIEWS' and rows:
                report.update(purge_rejected(root,folder,rows,report))
            reports.append(report)
            print(json.dumps(report,ensure_ascii=False),flush=True)
        except (OSError,ValueError,RuntimeError) as e:
            reports.append({'scan':folder.name,'status':'SKIPPED_ERROR','error':type(e).__name__})
            print('Dossier interrompu : '+type(e).__name__,flush=True)
            # If detection or storage is broken, abort rather than repeatedly attempt irreversible changes.
            save(OUT/'nettoyage-bilan.json',{'scans':reports})
            raise
        save(OUT/'nettoyage-bilan.json',{'scans':reports})
    cleaned=[r for r in reports if r.get('status')=='CLEANED']
    total=sum(r.get('photos_deleted',0) for r in reports)
    freed=sum(r.get('bytes_deleted',0) for r in reports)
    print(f'BILAN : {len(cleaned)}/{len(folders)} dossiers nettoyes | {total} photos supprimees | {freed/1024**3:.2f} Gio liberes',flush=True)
    return 0 if all(r.get('status') not in ('PARTIAL_ERROR','SKIPPED_ERROR') for r in reports) else 1

def review(root,folders,allow_delete):
    import tkinter as tk
    from tkinter import messagebox
    from PIL import ImageTk
    app=tk.Tk();app.title('ColorShift - 20 photos exterieures maximum par vehicule')
    app.geometry('1080x850')
    title=tk.Label(app,font=('Segoe UI',12,'bold'),wraplength=1050);title.pack(pady=5)
    instructions=tk.Label(app,text='Controle obligatoire : voiture entiere, exterieure, nette, seule et angles varies. Cliquer pour retirer ou ajouter. Aucun fichier ne sera efface sans validation du dossier.',wraplength=1040);instructions.pack()
    controls=tk.Frame(app);controls.pack(pady=5)
    grid=tk.Frame(app);grid.pack(fill='both',expand=True)
    footer=tk.Frame(app);footer.pack(pady=5)
    status=tk.Label(app,wraplength=1040);status.pack(pady=4)
    state={'index':-1,'rows':[],'selected':set(),'page':0,'mode':'selected','folder':None,'reports':[],'busy':False}
    def show():
        for w in grid.winfo_children():w.destroy()
        rows=state['rows'];selected=state['selected']
        if state['mode']=='selected':view=[r for r in rows if r['name'] in selected]
        elif state['mode']=='good':view=[r for r in rows if r['technical_ok']]
        else:view=rows
        pages=max(1,(len(view)+PAGE_SIZE-1)//PAGE_SIZE);state['page']=min(max(0,state['page']),pages-1)
        title.config(text=f"{state['index']+1}/{len(folders)} | {state['folder'].name if state['folder'] else ''} | {len(rows)} photos | {len(selected)}/20 retenues")
        status.config(text=f"Page {state['page']+1}/{pages} | {len(view)} images dans cet affichage. Vert = retenue ; rouge = hors seuil technique.")
        for i,r in enumerate(view[state['page']*PAGE_SIZE:(state['page']+1)*PAGE_SIZE]):
            pane=tk.Frame(grid,borderwidth=2,relief='ridge',bg='#307a43' if r['name'] in selected else '#a63b37' if not r['technical_ok'] else '#d9d9d9')
            pane.grid(row=i//5,column=i%5,padx=3,pady=3,sticky='nsew')
            try:
                with Image.open(state['folder']/r['name']) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((190,125))
                pic=ImageTk.PhotoImage(im)
                label=tk.Label(pane,image=pic,bg=pane['bg']);label.image=pic
            except (OSError,ValueError):label=tk.Label(pane,text='Image illisible',width=22,height=6)
            label.pack()
            def toggle(row=r):
                n=row['name']
                if n in state['selected']:state['selected'].remove(n)
                elif not row['technical_ok']:messagebox.showinfo('Qualite','Image hors seuil de nettete, exposition ou resolution.');return
                elif len(state['selected'])>=MAX_KEEP:messagebox.showinfo('Limite','Retirer une photo retenue avant de la remplacer.');return
                else:state['selected'].add(n)
                show()
            label.bind('<Button-1>',lambda e,f=toggle:f())
            tk.Button(pane,text=('Retirer ' if r['name'] in selected else 'Choisir ')+r['name'],command=toggle,font=('Segoe UI',8)).pack(fill='x')
        for c in range(5):grid.columnconfigure(c,weight=1)
    def mode(m):state.update(mode=m,page=0);show()
    def page(delta):state['page']+=delta;show()
    def propose():state['selected']=set(select_candidates(state['rows']));mode('selected')
    def advance():
        state['index']+=1
        if state['index']>=len(folders):
            save(OUT/'nettoyage-bilan.json',{'scans':state['reports']})
            messagebox.showinfo('Termine','Fin de la session. Le bilan local indique les suppressions effectuees.');app.destroy();return
        folder=folders[state['index']];state.update(folder=folder,rows=[],selected=set(),page=0,mode='selected')
        title.config(text=f"Analyse {state['index']+1}/{len(folders)} : {folder.name}")
        status.config(text='Lecture des photos en cours. Aucun effacement.');app.update_idletasks()
        try:
            verify_scope(root,folder)
            state['rows']=analyse(folder)
        except (OSError,ValueError) as e:
            messagebox.showwarning('Dossier ignore',str(e));state['reports'].append({'scan':folder.name,'status':'SKIPPED_ANALYSIS'});app.after(1,advance);return
        propose()
    def skip():
        state['reports'].append({'scan':state['folder'].name,'status':'SKIPPED'})
        save(OUT/'nettoyage-bilan.json',{'scans':state['reports']});advance()
    def approve():
        if not state['selected']:messagebox.showwarning('Selection vide','Aucune suppression : choisir au moins une photo valide ou ignorer le dossier.');return
        if state['mode']!='selected':mode('selected');messagebox.showinfo('Controle','Verifier la planche des photos retenues avant validation.');return
        if not allow_delete:messagebox.showinfo('Analyse','Mode lecture seule.');return
        try:
            data=approved_plan(root,state['folder'],state['rows'],state['selected'])
            size=sum(r['sig'][0]+(r['camera']['sig'][0] if r['camera'] else 0) for r in data['remove'])
            if not messagebox.askyesno('SUPPRESSION DEFINITIVE',f"Conserver {len(data['keep'])} photos exterieures, entieres et nettes, puis effacer DEFINITIVEMENT {len(data['remove'])} autres photos et leurs JSON associes ({size/1024**2:.1f} Mio) dans {data['scan']} ?\nSans corbeille ni sauvegarde. Confirmer seulement si toutes les photos retenues sont correctes."):return
            save(OUT/'nettoyage-plan.json',data)
            result=apply(root,data);state['reports'].append(result)
            save(OUT/'nettoyage-bilan.json',{'scans':state['reports']})
            print(json.dumps(result),flush=True)
            if result['errors']:messagebox.showwarning('Suppression incomplete','Une erreur a interrompu le dossier. Relancer le nettoyage pour recalculer la selection.')
            advance()
        except (OSError,ValueError) as e:messagebox.showerror('Dossier non valide',str(e))
    for label,cmd in [('Retenues',lambda:mode('selected')),('Candidates nettes',lambda:mode('good')),('Toutes les photos',lambda:mode('all')),('Page precedente',lambda:page(-1)),('Page suivante',lambda:page(1)),('Reproposer 20',propose)]:
        tk.Button(controls,text=label,command=cmd).pack(side='left',padx=3)
    tk.Button(footer,text='Valider la selection et supprimer le reste',command=approve,bg='#b52d29',fg='white',padx=10,pady=7).pack(side='left',padx=8)
    tk.Button(footer,text='Ignorer ce dossier (ne rien supprimer)',command=skip,padx=10,pady=7).pack(side='left',padx=8)
    tk.Button(footer,text='Fermer',command=app.destroy,padx=10,pady=7).pack(side='left',padx=8)
    app.after(1,advance);app.mainloop()

def main():
    p=argparse.ArgumentParser();p.add_argument('--delete',action='store_true');p.add_argument('--review',action='store_true');a=p.parse_args()
    root=Path.home()/'Downloads'/'0-200'
    if (OUT.parent/'worker.json').exists():
        print('Arreter ColorShift avant le nettoyage.');return 2
    if root.name!='0-200' or not root.is_dir() or not ordinary(root):raise ValueError('Dossier 0-200 introuvable ou non autorise')
    folders=list(scan_folders(root))
    print(f'Dossier cible : {root} | {len(folders)} dossiers de scans reconnus',flush=True)
    if not folders:
        print('Aucun dossier horodate avec maillage reconnu ; aucun fichier supprime.');return 2
    if a.review:
        review(root,folders,a.delete);return 0
    print('MODE AUTOMATIQUE : '+('SUPPRESSION DEFINITIVE sans corbeille' if a.delete else 'ANALYSE sans suppression'),flush=True)
    print('Maximum 20 photos ; scans analyses et rejetes supprimes integralement. Erreurs techniques : aucun effacement du scan non analyse.',flush=True)
    return automatic_cleanup(root,folders,a.delete)
if __name__=='__main__':raise SystemExit(main())
