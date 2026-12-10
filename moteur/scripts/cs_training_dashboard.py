"""Opt-in (via ENTRAINER) aggregate-only learning dashboard; no raw logs, assets, paths or names."""
import datetime,json,math,os,subprocess,time
from pathlib import Path
from incidents import ROOT,REPO,revision
ISSUE=6
FILE=ROOT/'local'/'training-dashboard.json'
INTERVAL=60
ENUMS={
    'status':{'RUNNING','STOPPED','FAILED','PLATEAU','CYCLES_COMPLETE','COMPLETE','WAITING','DISK_LOW'},
    'phase':{'STARTUP','CORPUS','INITIAL_TRAINING','TRAINING','VALIDATION','TEST','OBSERVATION','CYCLE_DONE','BETWEEN_CYCLES','FINISHED'},
    'stage':{'photo','mesh','both'},
    'focus':{'photo','both'},
    'photo_architecture':{'FLOW_64','REFERENCE_128','MULTI_REFERENCE_128','SPATIAL_REFERENCE_256','POSE_PROGRESSIVE_2048'},
    'observation_decision':{'ACCEPTED','REJECTED'},
    'observation_mode':{'NEW_REFERENCES','REHEARSAL'},
    'dataset':{'COLORSHIFT_SYNTHETIC','COLORSHIFT_REVIEWED_REAL','REVIEWED_CUSTOM','COLORSHIFT_WEAK_REAL'},
    'collection_status':{'COLLECTING','OFFLINE','COLLECTION_ERROR','RATE_LIMITED','CACHE_FULL','EXHAUSTED','DISK_LOW','TIME_BUDGET','LOCAL_REHEARSAL'},
    'photo_gate':{'PASSED','BLOCKED'},
    'decision':{'ACCEPTED','REJECTED','PENDING'},
    'variant':{'silhouette','robust_views','standard'},
    'observation':{'NO_LIBRARY','NOT_APPROVED','LIBRARY_UNAVAILABLE','WAITING_FOR_DATA','MORE_PHOTOS','ALL_SEEN','NO_NEW_PHOTOS','BLOCKED','RUNNING','REHEARSAL'},
}
COUNTS={'cycle','epoch','epochs','batch','batches','samples','references_seen','references_total','accepted','rejected','consecutive_rejections','elapsed_seconds','observation_pass','web_pending','web_approved','web_rejected','web_brands','weak_photos','weak_models','weak_validation','weak_test','weak_cycles','photo_heldout_groups','photo_hr_2k_steps','photo_hr_val_count','wait_seconds','collection_retry_seconds','collection_candidates_done','collection_candidates_total','collection_accepted','photo_real_angle_count','turbo_batch','turbo_workers','turbo_prefetch','turbo_retries','turbo_photo_updates','turbo_peak_mib'}
SCORES={'photo','mesh_reference','mesh_generated'}
LOSSES={'train_loss','validation_loss','observation_before','observation_after','observation_best','visual_before','visual_candidate','visual_best','flow_loss','weak_photo_loss','weak_mesh_loss','photo_heldout','photo_diversity','photo_detail','photo_pose_accuracy','photo_hr_loss','photo_hr_baseline','photo_real_angle_accuracy','turbo_examples_hour'}
def number(v,lo,hi):
    return type(v) in (float,int) and math.isfinite(v) and lo<=v<=hi
def sanitize(data):
    out={}
    for k,values in ENUMS.items():
        v=data.get(k)
        if isinstance(v,str) and v in values:out[k]=v
    for k in COUNTS:
        v=data.get(k)
        if type(v) is int and 0<=v<=10**9:out[k]=v
    for k in LOSSES:
        v=data.get(k)
        if number(v,0,10**6):out[k]=round(v,8)
    for k in ('scores','candidate','test_scores'):
        v=data.get(k)
        if isinstance(v,dict):
            out[k]={s:round(v[s],4) for s in SCORES if number(v.get(s),0,100)}
    return out
def render(data,updated,rev):
    d=sanitize(data)
    def val(k):return str(d.get(k,'—'))
    def score(k,s):return f"{d[k][s]:.2f}" if s in d.get(k,{}) else '—'
    labels={'RUNNING':'En cours','STOPPED':'Arrêté','FAILED':'Erreur','PLATEAU':'Plateau atteint','CYCLES_COMPLETE':'Cycles terminés','COMPLETE':'Terminé','WAITING':'En attente','DISK_LOW':'Arrêt de protection : espace disque insuffisant'}
    phases={'STARTUP':'Démarrage','CORPUS':'Préparation du corpus','INITIAL_TRAINING':'Apprentissage initial','TRAINING':'Entraînement','VALIDATION':'Évaluation','TEST':'Test indépendant','OBSERVATION':'Observation de photos réelles','CYCLE_DONE':'Cycle terminé','BETWEEN_CYCLES':'Pause entre cycles','FINISHED':'Fin de session'}
    stage={'photo':'Photo','mesh':'3D','both':'Photo + 3D'}.get(d.get('stage'),'—')
    lines=['## ColorShift — apprentissage des IA',f"**État : {labels.get(d.get('status'),'En attente')}**  ",f"Dernière mesure locale : **{updated} UTC**  ",f"Phase : {phases.get(d.get('phase'),'—')} · IA : {stage}",'', '### Progression', '| Indicateur | Valeur |','|---|---:|',f"| Cycle | {val('cycle')} |",f"| Priorité | { {'photo':'Photo','both':'Photo + 3D'}.get(d.get('focus'),'—') } |",f"| Variante testée | {val('variant')} |",f"| Époque | {val('epoch')} / {val('epochs')} |"]
    if d.get('batches',0)>0 and d.get('batch',0)<=d['batches']:
        pct=100*d.get('batch',0)/d['batches'];bar='█'*int(pct/5)+'░'*(20-int(pct/5))
        lines.append(f"| Progression de la phase | {bar} {pct:.1f} % |")
    for k,label in [('samples','Véhicules du corpus'),('accepted','Cycles acceptés (session)'),('rejected','Cycles rejetés (session)'),('consecutive_rejections','Rejets consécutifs'),('elapsed_seconds','Durée de session (s)')]:
        lines.append(f'| {label} | {val(k)} |')
    lines+=['', '### Scores de validation (sur 100)', '| Critère | Poids conservés | Dernier candidat |','|---|---:|---:|']
    for k,label in [('photo','Photo'),('mesh_reference','3D depuis références'),('mesh_generated','3D depuis images générées')]:
        lines.append(f"| {label} | {score('scores',k)} | {score('candidate',k)} |")
    lines+=[f"Décision : { {'ACCEPTED':'Accepté','REJECTED':'Rejeté','PENDING':'En attente'}.get(d.get('decision'),'—') }",'',f"Corpus : {d.get('dataset','—')}. Scores expérimentaux, pas de qualification commerciale.",'', '### Observation des photos réelles (branche séparée)',f"État : {val('observation')}  ",f"Passe d’apprentissage : {val('observation_pass')} · {val('observation_mode')}  ",f"Photos examinées : {val('references_seen')} / {val('references_total')}  ",f"Perte avant / candidat : {val('observation_before')} / {val('observation_after')}  ",f"Perte conservée (ancien modèle) : {val('observation_best')}",f"Architecture : {val('photo_architecture')}  ",f"Distance visuelle avant / candidat : {val('visual_before')} / {val('visual_candidate')}  ",f"Distance visuelle conservée (plus basse = meilleure selon ce proxy) : {val('visual_best')}  ",f"Perte flow : {val('flow_loss')} · Décision : {val('observation_decision')}","Distance visuelle = statistique expérimentale, pas une mesure d'identité ou de réalisme certifié.",'','### Collecte web (photos candidates)',f"Marques découvertes : {val('web_brands')}  ",f"En attente de validation : {val('web_pending')}  ",f"Approuvées : {val('web_approved')} · Rejetées : {val('web_rejected')}",'','### Autres mesures',f"Perte d'entraînement / validation initiale : {val('train_loss')} / {val('validation_loss')}",f"Test indépendant Photo / 3D référence / 3D générée : {score('test_scores','photo')} / {score('test_scores','mesh_reference')} / {score('test_scores','mesh_generated')}",'',f"Révision : `{rev}`",'','Actualisation au mieux toutes les 60 secondes pendant les étapes instrumentées, plus début et fin. Une date ancienne ne confirme pas que le PC fonctionne. Photos, fichiers 3D, poids, identités des références, chemins, secrets et journaux bruts restent locaux.']
    if d.get('dataset')=='COLORSHIFT_WEAK_REAL':
        lines+=['','### V4 autonome (sans 3DRealCar)',f"Collecte : {val('collection_status')} · Photos réelles retenues : {val('weak_photos')}",f"Groupes catalogue : {val('weak_models')} · Validation : {val('weak_validation')} photos · Test : {val('weak_test')} photos",f"Cycles réels acceptés (cumul) : {val('weak_cycles')}",f"Pertes faibles réelles (plus bas = meilleur proxy) : Photo visible {val('weak_photo_loss')} / silhouette 3D {val('weak_mesh_loss')}","Les scores sur 100 ci-dessus sont mesurés sur le prior procédural, pas sur une géométrie réelle. Les pertes réelles ne certifient ni les angles cachés ni l'identité."]
    if d.get('photo_architecture') in ('SPATIAL_REFERENCE_256','POSE_PROGRESSIVE_2048'):lines+=['','### Photo — validation indépendante',f"Perte vue cachée : {val('photo_heldout')} · Groupes : {val('photo_heldout_groups')}",f"Diversité : {val('photo_diversity')} · Détails internes : {val('photo_detail')} · Autorisation 3D : {val('photo_gate')}","Indicateurs expérimentaux, pas de certification de fidélité."]
    if d.get('photo_architecture')=='POSE_PROGRESSIVE_2048':lines+=['', '### Photo V6 — apprentissage 2K',f"Exercices 2K : {val('photo_hr_2k_steps')} · Cibles 2K exclues : {val('photo_hr_val_count')}",f"Angles corrects (prior) : {val('photo_pose_accuracy')} · Erreur 2K / interpolation : {val('photo_hr_loss')} / {val('photo_hr_baseline')}"]
    return '\n'.join(lines)+'\n'
def send(body):
    return subprocess.run(['gh','issue','edit',str(ISSUE),'--repo',REPO,'--body',body],capture_output=True,encoding='utf-8',errors='replace',timeout=12,env={**os.environ,'GH_PROMPT_DISABLED':'1'}).returncode==0
# The trainer can publish remote summaries without blocking local work.
# At most one request in flight; later updates replace no local measurements.
_sync_pool=None
_sync_future=None
def publish_remote(body):
    try:
        if send(body):print('Suivi apprentissage GitHub actualise.',flush=True)
        else:print('Suivi GitHub indisponible : entrainement local poursuivi.',flush=True)
    except (OSError,subprocess.SubprocessError):print('Suivi GitHub indisponible : entrainement local poursuivi.',flush=True)

def remote_update(body,background=False):
    global _sync_pool,_sync_future
    if background:
        if _sync_future is not None and not _sync_future.done():return
        if _sync_pool is None:
            from concurrent.futures import ThreadPoolExecutor
            _sync_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='cs-dashboard')
        _sync_future=_sync_pool.submit(publish_remote,body)
    else:
        if _sync_future is not None:_sync_future.result()
        publish_remote(body)

def update(force=False,reset=False,enabled=None,sync=True,async_sync=False,**changes):
    if enabled is None:enabled=os.environ.get('CS_TRAINING_SYNC')=='1'
    if not enabled:return
    try:
        now=time.time()
        previous=json.loads(FILE.read_text(encoding='utf-8')) if FILE.is_file() and not reset else {}
        data=sanitize({**previous.get('data',{}),**changes})
        started=now if reset else previous.get('started',now)
        data['elapsed_seconds']=max(0,int(now-started))
        rev=previous.get('revision') or revision()
        updated=datetime.datetime.fromtimestamp(now,datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        snapshot={'data':data,'started':started,'revision':rev,'updated':updated,'last_attempt':previous.get('last_attempt',0)}
        publish=sync and (force or now-snapshot['last_attempt']>=INTERVAL)
        if publish:snapshot['last_attempt']=now
        # The local/mobile snapshot must be available before a slow GitHub call.
        FILE.parent.mkdir(parents=True,exist_ok=True)
        tmp=FILE.with_suffix('.tmp');tmp.write_text(json.dumps(snapshot,ensure_ascii=False,allow_nan=False),encoding='utf-8');tmp.replace(FILE)
        if publish:remote_update(render(data,updated,rev),background=async_sync)
    except (OSError,ValueError,TypeError,AttributeError,OverflowError):
        print('Suivi local indisponible ; apprentissage poursuivi.',flush=True)
if __name__=='__main__':
    import sys
    if len(sys.argv)==2 and sys.argv[1]=='stop':
        if FILE.is_file():update(force=True,enabled=True,status='STOPPED',phase='FINISHED')
