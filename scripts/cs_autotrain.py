"""Autonomous reward-gated learning. Own networks generate trials; independent targets grade them.
Selection over trained candidates, not reinforcement learning via a policy-gradient algorithm."""
import argparse,csv,gc,json,math,os,random,shutil,subprocess,sys,time,traceback,uuid
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,ConcatDataset,Dataset
from cs_models import VERSION,VIEWS,RECON_VIEWS,IMAGE_SIZE,text_tokens,camera_features
from cs_dataset import VehicleDataset,load_manifest,digest
from cs_synthetic import build,geometry,render,FAMILIES
from cs_rewards import evaluate,accept
from train_colorshift import model_for,epoch,atomic_torch
from incidents import record,classify,flush
from cs_real_observation import observe_once
from cs_training_dashboard import update as dashboard
from cs_curriculum import plan,loss_for_variant
from cs_web_photos import start as start_web_collection,catalog_root as web_root,stats as web_stats
ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'local/cs-weights'
SCORER=1
def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def active(ds_hash):
    p=WEIGHTS/'active.json'
    if not p.is_file():return None
    d=json.loads(p.read_text(encoding='utf-8'));folder=(WEIGHTS/d['folder']).resolve()
    if not folder.is_relative_to(WEIGHTS.resolve()):raise ValueError('Invalid active weights')
    if d.get('dataset_sha256')!=ds_hash:return None
    if not all((folder/(s+'.pt')).is_file() for s in ('photo','mesh')):return None
    return folder
def load_pair(folder,ds_hash,device):
    models={};meta={}
    for s in ('photo','mesh'):
        c=torch.load(folder/(s+'.pt'),map_location='cpu',weights_only=True)
        if c.get('architecture')!=VERSION or c.get('dataset_sha256')!=ds_hash or c.get('stage')!=s or c.get('origin')!='COLORSHIFT_RANDOM_INIT':raise ValueError('Incompatible own checkpoint')
        model=model_for(s);model.load_state_dict(c['state_dict'],strict=True);models[s]=model.to(device);meta[s]=c
    return models,meta
class NewExercises(Dataset):
    """New procedural designs for practice only. No generated output becomes its own target."""
    def __init__(self,cycle,stage):
        self.items=[];self.stage=stage
        for i,family in enumerate(FAMILIES):
            seed=10_000_000+cycle*100+i
            lab=geometry(family,seed)
            indices=range(24) if stage=='photo' else RECON_VIEWS
            views=[]
            for j in indices:
                im=np.asarray(render(lab,*VIEWS[j],size=48),dtype=np.float32)/255
                im[:,:,:3]*=im[:,:,3:4]
                views.append(torch.from_numpy(im.transpose(2,0,1).copy())*2-1)
            name=f'ColorShift {family} exercice {cycle}-{i}'
            if stage=='photo':
                self.items.extend((image,text_tokens(name),camera_features(*VIEWS[j])) for j,image in zip(indices,views))
            else:self.items.append((torch.stack(views),torch.from_numpy((lab>0).astype(np.float32))))
    def __len__(self):return len(self.items)
    def __getitem__(self,i):return self.items[i]
def main():
    p=argparse.ArgumentParser();p.add_argument('--cycles',type=int,default=0,help='0: unlimited cycles; optional --patience limits rejections');p.add_argument('--patience',type=int,default=0,help='0: no plateau stop');p.add_argument('--batch',type=int,default=2);p.add_argument('--focus',choices=['both','photo'],default='both');p.add_argument('--synthetic',action='store_true');p.add_argument('--manifest',type=Path);a=p.parse_args()
    if a.cycles<0 or a.patience<0 or a.batch<1:raise ValueError('Invalid loop settings')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    device='cuda';print('GPU:',torch.cuda.get_device_name(0),flush=True)
    print('MODE CONTINU : aucun arret sur plateau.' if a.patience==0 else f'Arret sur plateau apres {a.patience} rejets.',flush=True)
    print('PRIORITE PHOTO : poids 3D conserves, controle de non-regression maintenu.' if a.focus=='photo' else 'Alternance Photo / 3D.',flush=True)
    dashboard(phase='CORPUS',stage='both',focus=a.focus)
    real=ROOT/'source/training/dataset.json'
    manifest=(a.manifest.resolve() if a.manifest else (real if real.is_file() and not a.synthetic else build(ROOT/'source/training/synthetic-v1-60',60)))
    data=load_manifest(manifest);rows=data['samples'];ds_hash=digest(manifest)
    dashboard(dataset=data.get('origin','REVIEWED_CUSTOM'),samples=len(rows))
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    current=active(ds_hash)
    if current is None:
        print('Phase initiale : observation et apprentissage supervise.',flush=True)
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts/train_colorshift.py'),'--manifest',str(manifest),'--epochs','10','--batch',str(a.batch)],check=True)
        current=active(ds_hash)
        if current is None:raise ValueError('Initial training did not activate a complete pair')
    work=ROOT/'local'/'autotrain'/ds_hash[:16];work.mkdir(parents=True,exist_ok=True)
    state_path=work/'state.json';state=json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
    cycle=int(state.get('cycle',0));stale=0
    # Always rescore current checkpoints at startup, including old V0.1 weights.
    models,meta=load_pair(current,ds_hash,device)
    dashboard(cycle=cycle,phase='VALIDATION',stage='both',epoch=None,epochs=None,batch=0,batches=len([r for r in rows if r['split']=='validation']))
    baseline,details=evaluate(models['photo'],models['mesh'],manifest,rows,device)
    print('POINTS INITIAUX /100 : '+json.dumps(baseline),flush=True)
    dashboard(scores=baseline,decision='PENDING')
    save(state_path,dict(scorer=SCORER,cycle=cycle,active=current.name,scores=baseline,status='RUNNING',dataset_origin=data.get('origin','REVIEWED_CUSTOM')))
    del models,meta;gc.collect();torch.cuda.empty_cache()
    web_stop=start_web_collection()
    done=0;pending_refs=False;accepted_count=0;rejected_count=0
    stage_rejections={'photo':0,'mesh':0}
    while (not a.cycles or done<a.cycles) and (not a.patience or stale<a.patience or pending_refs):
        # Keep space for atomic checkpoints; never delete existing learned weights.
        if shutil.disk_usage(WEIGHTS).free<2*1024**3:
            print('ESPACE DISQUE INSUFFISANT : arret de protection, poids conserves.',flush=True)
            save(state_path,dict(scorer=SCORER,cycle=cycle,active=current.name,scores=baseline,status='DISK_LOW',consecutive_rejections=stale,dataset_origin=data.get('origin','REVIEWED_CUSTOM')))
            dashboard(force=True,status='DISK_LOW',phase='FINISHED',stage='both',scores=baseline,batch=None,batches=None)
            return 0
        cycle+=1;done+=1
        stage='photo' if a.focus=='photo' or cycle%2 else 'mesh'
        variant,lr=plan(stage,stage_rejections[stage])
        dashboard(cycle=cycle,stage=stage,phase='TRAINING',epoch=1,epochs=1,batch=0,batches=None,decision='PENDING',variant=variant)
        print(f'CYCLE {cycle} | {stage} | apprentissage et generation de nouveaux essais | variante={variant} | lr={lr}',flush=True)
        models,meta=load_pair(current,ds_hash,device)
        candidate=models[stage]
        torch.manual_seed(42000+cycle);torch.cuda.manual_seed_all(42000+cycle)
        train_set=VehicleDataset(manifest,rows,'train',stage)
        if data.get('origin')=='COLORSHIFT_SYNTHETIC':
            train_set=ConcatDataset([train_set,NewExercises(cycle,stage)])
        loader=DataLoader(train_set,batch_size=a.batch,shuffle=True,num_workers=0)
        opt=torch.optim.AdamW(candidate.parameters(),lr=lr)
        loss=epoch(candidate,loader,stage,device,opt,progress=f'Cycle {cycle} {stage}',candidate_loss=loss_for_variant(variant))
        del opt,loader,train_set
        dashboard(phase='VALIDATION',batch=0,batches=len([r for r in rows if r['split']=='validation']))
        new,details=evaluate(models['photo'],models['mesh'],manifest,rows,device)
        delta={k:new[k]-baseline[k] for k in baseline}
        approved=accept(baseline,new,stage)
        record_row=dict(cycle=cycle,stage=stage,lr=lr,training_loss=loss,accepted=approved,photo=new['photo'],mesh_reference=new['mesh_reference'],mesh_generated=new['mesh_generated'],delta_photo=delta['photo'],delta_mesh_reference=delta['mesh_reference'],delta_mesh_generated=delta['mesh_generated'])
        print('POINTS /100 : '+json.dumps(new),flush=True)
        print('GAIN/PERTE : '+json.dumps(delta),flush=True)
        if approved:
            if shutil.disk_usage(WEIGHTS).free<2*1024**3:
                print('ESPACE DISQUE INSUFFISANT : candidat non sauvegarde, poids actifs conserves.',flush=True)
                save(state_path,dict(scorer=SCORER,cycle=cycle-1,active=current.name,scores=baseline,status='DISK_LOW',consecutive_rejections=stale,dataset_origin=data.get('origin','REVIEWED_CUSTOM')))
                dashboard(force=True,status='DISK_LOW',phase='FINISHED',stage='both',scores=baseline,batch=None,batches=None)
                return 0
            # Write a complete immutable pair first, then replace the small active pointer.
            target=WEIGHTS/(ds_hash[:16]+'-auto-'+str(cycle)+'-'+uuid.uuid4().hex[:8]);target.mkdir()
            other='mesh' if stage=='photo' else 'photo'
            shutil.copyfile(current/(other+'.pt'),target/(other+'.pt'))
            c=meta[stage];c['state_dict']={k:v.detach().cpu().clone() for k,v in candidate.state_dict().items()};c['reward_scores']=new;c['reward_cycle']=cycle;c['candidate_variant']=variant;c['qualified']=False
            atomic_torch(target/(stage+'.pt'),c)
            save(target/'reward-report.json',dict(scorer=SCORER,cycle=cycle,scores=new,validation=details,qualified=False))
            save(WEIGHTS/'active.json',dict(folder=target.name,dataset_sha256=ds_hash))
            current=target;baseline=new;stale=0;accepted_count+=1;stage_rejections[stage]=0
            print('ACCEPTE : nouveaux poids conserves.',flush=True)
        else:
            stale+=1;rejected_count+=1;stage_rejections[stage]+=1;print('REJETE : retour aux meilleurs poids acceptes.',flush=True)
        file=work/'scores.csv'
        with file.open('a',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(record_row))
            if f.tell()==0:writer.writeheader()
            writer.writerow(record_row)
        with (work/'candidate-variants.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'cycle':cycle,'stage':stage,'variant':variant,'lr':lr,'accepted':approved})+'\n')
        save(state_path,dict(scorer=SCORER,cycle=cycle,active=current.name,scores=baseline,status='RUNNING',consecutive_rejections=stale,dataset_origin=data.get('origin','REVIEWED_CUSTOM'),candidate_variant=variant))
        dashboard(phase='CYCLE_DONE',scores=baseline,candidate=new,decision='ACCEPTED' if approved else 'REJECTED',accepted=accepted_count,rejected=rejected_count,consecutive_rejections=stale,train_loss=loss,batch=None,batches=None)
        del models,meta,candidate;gc.collect();torch.cuda.empty_cache()
        try:
            dashboard(phase='OBSERVATION',stage='photo',batch=None,batches=None)
            try:
                root=web_root()
                if root:dashboard(**web_stats(root))
            except (OSError,ValueError,TypeError):pass
            observation_status=observe_once(current,device=device,batch=a.batch)
            pending_refs=observation_status=='MORE_PHOTOS'
            dashboard(observation=observation_status)
        except Exception as e:
            dashboard(observation='BLOCKED')
            pending_refs=False;print('Observation references bloquee : '+type(e).__name__,flush=True);record('photo',classify(e));flush()
        gc.collect();torch.cuda.empty_cache()
    web_stop.set()
    status='PLATEAU' if a.patience and stale>=a.patience else 'CYCLES_COMPLETE'
    # Test split is not used to select checkpoints. Report only on normal loop completion.
    models,meta=load_pair(current,ds_hash,device)
    dashboard(phase='TEST',stage='both',batch=0,batches=len([r for r in rows if r['split']=='test']))
    test,details=evaluate(models['photo'],models['mesh'],manifest,rows,device,split='test')
    save(work/'test-report.json',dict(scorer=SCORER,cycle=cycle,scores=test,details=details,qualified=False))
    save(state_path,dict(scorer=SCORER,cycle=cycle,active=current.name,scores=baseline,status=status,consecutive_rejections=stale,dataset_origin=data.get('origin','REVIEWED_CUSTOM')))
    dashboard(force=True,status=status,phase='FINISHED',stage='both',scores=baseline,test_scores=test,batch=None,batches=None)
    print(status+' | meilleurs points : '+json.dumps(baseline),flush=True)
    print('Aucune qualification automobile reelle. Rapports : '+str(work),flush=True)
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except KeyboardInterrupt:
        print('Interruption : derniers poids acceptes conserves.',flush=True);raise SystemExit(130)
    except Exception as e:
        traceback.print_exc();record('worker',classify(e));flush();raise
