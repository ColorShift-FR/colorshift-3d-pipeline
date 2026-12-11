'use strict';
const $=id=>document.getElementById(id);
let offset=0,mode='pending',snapshot=null,gallerySnapshot=null,active='dashboard',busy=false,signedIn=false,programSubmitting=false;
let previewOptions=[],previewPending=false,angleOptions=[],pilotPending=false;
const notice=s=>{$('notice').textContent=s};
function node(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n}
function showLogin(){signedIn=false;$('workspace').hidden=true;$('login').hidden=false;$('connection').textContent='Connexion requise';$('ref-list').replaceChildren();snapshot=null;gallerySnapshot=null;$('view-grid').replaceChildren()}
async function request(path,data){
    const res=await fetch(path,{credentials:'same-origin',cache:'no-store',...(data===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-CS-Request':'1'},body:JSON.stringify(data)})});
    if(res.status===401){showLogin();throw Error(path==='/api/login'?'Code incorrect':'Connexion requise')}
    const out=await res.json();if(!res.ok)throw Error(out.error||'Erreur '+res.status);return out
}
function showWorkspace(){signedIn=true;$('login').hidden=true;$('workspace').hidden=false;$('connection').textContent='PC accessible'}
function fmt(x){return typeof x==='number'?x.toLocaleString('fr-FR',{maximumFractionDigits:4}):'—'}
function pct(x){return typeof x==='number'?fmt(x*100)+' %':'—'}
async function status(){
    const s=await request('/api/status');snapshot=s;showWorkspace();
    const d=s.data||{},m=s.metrics||{};
    const workerKnown=s.programs?.available===true;
    const stopped=workerKnown&&!s.programs.worker_lock&&!s.programs.busy;
    $('connection').textContent=stopped?'Aucun traitement':s.age===null?'Aucun suivi':s.age>180?'Mesure ancienne':'PC accessible';
    $('cycle').textContent='Cycle '+(d.cycle??'—');
    const phases={STARTUP:'Démarrage',CORPUS:'Collecte et préparation des références',INITIAL_TRAINING:'Initialisation',TRAINING:'Entraînement',VALIDATION:'Validation',CYCLE_DONE:'Cycle terminé',BETWEEN_CYCLES:'Pause entre cycles',FINISHED:'Terminé'};
    const states={RUNNING:'En cours',WAITING:'En attente',STOPPED:'Arrêté',FAILED:'Erreur',COMPLETE:'Terminé',DISK_LOW:'Disque insuffisant'};
    $('phase').textContent=stopped?'Aucun traitement détecté · dernières mesures conservées':(states[d.status]||d.status||'—')+' · '+(phases[d.phase]||d.phase||'—');
    const progress=['CYCLE_DONE','BETWEEN_CYCLES'].includes(d.phase)?100:(d.phase==='TRAINING'&&d.batches>0?Math.max(0,Math.min(100,Math.round(100*(d.batch||0)/d.batches))):null);
    if(progress===null)$('progress').removeAttribute('value');else $('progress').value=progress;
    const retry=Math.max(0,(d.collection_retry_seconds||0)-(s.age||0));
    const collectionReasons={RATE_LIMITED:'Limitation du fournisseur',OFFLINE:'Réseau indisponible',COLLECTION_ERROR:'Collecte reportée',EXHAUSTED:'Catalogue épuisé',CACHE_FULL:'Cache plein'};
    let label=progress===null?'Progression indisponible pour cette phase':progress+' % du cycle affiché';
    if(!stopped&&d.phase==='CORPUS')label=d.collection_candidates_total>0?'Collecte : '+(d.collection_candidates_done||0)+' / '+d.collection_candidates_total+' candidats · '+(d.collection_accepted||0)+' retenues':'Préparation du corpus local';
    if(!stopped&&d.phase==='BETWEEN_CYCLES')label='Prochain cycle dans '+Math.max(0,(d.wait_seconds||0)-(s.age||0))+' s';
    if(!stopped&&retry>0&&collectionReasons[d.collection_status])label+=' · '+collectionReasons[d.collection_status]+' : collecte dans ~'+Math.ceil(retry/60)+' min, apprentissage local maintenu';
    $('progress-label').textContent=label;
    const c=s.collection||{};
    const collectorAge=typeof c.updated==='number'?Math.max(0,Date.now()/1000-c.updated):null;
    const cRetry=Math.max(0,(c.retry_at||0)-Date.now()/1000);
    const collectionText=stopped?'Collecte arrêtée':collectorAge===null?'Collecte parallèle : pas encore de mesure':collectorAge>180?'Collecte CPU : mesure ancienne':c.status==='PAUSED'?'Collecte CPU : en pause':c.status==='STOPPED'?'Collecte CPU : arrêtée':cRetry>5?'Collecte CPU : '+(collectionReasons[c.status]||c.status)+' · reprise dans ~'+Math.ceil(cRetry/60)+' min':c.total>0?'Collecte CPU : '+(c.done||0)+' / '+c.total+' candidats · '+(c.accepted||0)+' nouvelles photos':'Collecte CPU : recherche et préparation';
    if($('collection-live')){
        $('collection-live').textContent=collectionText;
        $('collection-live').hidden=collectorAge===null;
    }
    $('updated').textContent='Dernière mesure : '+(s.updated||'—')+' UTC'+(s.age===null?'':' · il y a '+Math.round(s.age/60)+' min');
    $('pause-state').textContent=s.pause_requested?'Pause demandée (après sauvegarde)':'Aucune pause demandée';$('pause-training').disabled=s.pause_requested;$('resume-training').disabled=!s.pause_requested;
    renderPrograms(s.programs||{});
    $('mesh').textContent=d.photo_gate==='PASSED'?'Porte Photo franchie · vérifier le résultat 3D':d.stage==='mesh'?'3D : apprentissage calibré indépendant · publication bloquée':'3D : apprentissage calibré à chaque cycle · publication bloquée';
    $('open-2k').hidden=!s.has_2k;$('download-mesh').hidden=!s.has_mesh;
    renderMetrics(s);
}
function displayMetric(value,format='number'){
    if(typeof value!=='number'||!Number.isFinite(value))return 'Non mesuré';
    return (format==='percent'?value*100:value).toLocaleString('fr-FR',{maximumFractionDigits:format==='percent'?1:format==='count'?0:4})+(format==='percent'?' %':'')
}
function renderMetrics(s){
    const d=s.data||{},m=s.metrics||{},root=$('metrics');
    const expanded=new Set([...root.querySelectorAll('details[open]')].map(e=>e.dataset.section));
    root.replaceChildren();
    // These are the experimental Photo V15 gates, not a percent-complete estimate.
    const current=m.metrics_version===15;
    const valid=v=>typeof v==='number'&&Number.isFinite(v);
    function group(name,description,collapse=false){
        const el=node(collapse?'details':'section',undefined,'metric-section');
        el.dataset.section=name;
        if(collapse){el.open=expanded.has(name);el.append(node('summary',name))}
        else el.append(node('h2',name));
        el.append(node('p',description,'muted'));root.append(el);return el
    }
    function row(parent,label,value,format,description,target='',pass=null){
        const el=node('div',undefined,'metric-row');
        const head=node('div',undefined,'metric-heading');head.append(node('span',label),node('strong',displayMetric(value,format)));el.append(head);
        if(target){
            const measured=valid(value)&&pass!==null;
            const state=!current?'Seuil V15 indicatif':!measured?'À mesurer':pass?'Objectif atteint':'À améliorer';
            const line=node('div',undefined,'metric-target');
            line.append(node('span',target),node('span',state,'metric-state '+(!current||!measured?'neutral':pass?'met':'unmet')));el.append(line)
        }
        el.append(node('p',description,'muted'));parent.append(el)
    }
    function min(parent,label,key,threshold,format,desc){
        const v=m[key];row(parent,label,v,format,desc,'Objectif ≥ '+displayMetric(threshold,format),valid(v)?v>=threshold:null)
    }
    function max(parent,label,key,threshold,format,desc){
        const v=m[key];row(parent,label,v,format,desc,'Objectif ≤ '+displayMetric(threshold,format),valid(v)?v<=threshold:null)
    }
    const overview=group('État de la qualité',s.report_cycle?'Mesures du candidat au cycle '+s.report_cycle+' · critères expérimentaux V'+(m.metrics_version??'—'):'Aucun rapport de validation disponible.');
    overview.append(node('p',s.photo_ready?'Photo retenue : autorisation de la phase 3D':'Photo retenue : passage à la 3D bloqué','quality-headline'));
    if(s.candidate_photo_ready===true||s.candidate_photo_ready===false)overview.append(node('p',s.candidate_photo_ready?'Dernier candidat : critères franchis.':'Dernier candidat : critères non franchis.','muted'));
    if(!current)overview.append(node('p','Les seuils affichés sont ceux de V15 ; les anciennes mesures ne sont pas déclarées conformes.','muted'));
    if(current){
        const geometryOK=valid(m.gallery_order)&&m.gallery_order>=.8&&valid(m.gallery_iou)&&m.gallery_iou>=.65&&valid(m.top_iou)&&m.top_iou>=.6;
        if(geometryOK)overview.append(node('p','Géométrie fictive : les trois objectifs principaux sont atteints.','quality-note'));
        if(valid(m.passed_fraction)&&m.passed_fraction<.8)overview.append(node('p','Priorité : améliorer les galeries de voitures réelles.','quality-note'));
        if(!valid(m.real_angle_accuracy))overview.append(node('p','Angles réels : pas encore de mesure exploitable.','quality-note'));
    }
    overview.append(node('p','Aucun score global d’apprentissage : chaque critère est indépendant. Une bonne géométrie fictive ne garantit pas une bonne photo réelle.','muted'));
    const photo=group('1. Qualité des voitures réelles','Priorité : reconnaître fidèlement le véhicule, sans flou ni vues répétées.');
    min(photo,'Galeries réelles conformes','passed_fraction',.8,'percent','Part des exercices dont la galerie entière passe les contrôles de netteté, cadrage et diversité.');
    min(photo,'Galeries sans fragmentation','intact_gallery_fraction',.8,'percent','Part des galeries dont les neuf silhouettes comportent au moins 90 % de leur surface visible dans une même composante. Ce contrôle ne garantit pas la fidélité au modèle.');
    max(photo,'Erreur des détails visibles','observed_detail_error',.32,'number','Reconstruction de photos réelles réservées à la validation à 512 px. Plus bas est préférable. Ce test ne mesure pas une rotation.');
    min(photo,'Photos 512 évaluées','observed_detail_count',2,'count','Cibles réelles natives de validation, distinctes du train.');
    max(photo,'Erreur de détails des nouvelles vues','novel_detail_error',.48,'number','Comparaison alignée avec des cibles réelles dont l’angle est annoté ; plus bas est préférable.');
    min(photo,'Nouvelles vues 512 annotées','novel_detail_count',2,'count','Cibles réelles cachées et orientées, distinctes des reconstructions observées.');
    max(photo,'Erreur de netteté des nouvelles vues','sharpness_error',.38,'number','Comparaison du contraste local et des bandes de fréquence avec la cible.');
    max(photo,'Erreur de structure des nouvelles vues','structure_error',.42,'number','Comparaison des régions et de leur couverture avec la cible réelle, sans imposer de pièces fictives.');
    max(photo,'Déficit de détail (anti-flou)','blob_score',.35,'number','Manque de contraste local par rapport à la cible ; pas une probabilité ni un détecteur de roues.');
    row(photo,'Netteté des photos observées',m.observed_sharpness_error,'number','Mesure indépendante sur les photos 512 de validation, pas sur les vues inédites.');
    row(photo,'Structure des photos observées',m.observed_structure_error,'number','Erreur de régions sur les photos observées.');
    row(photo,'Déficit de détail observé',m.observed_blob_score,'number','Contraste manquant dans les reconstructions observées.');
    min(photo,'Netteté des détails','detail',.015,'number','Contraste des détails à l’intérieur de la carrosserie. Plus haut est préférable.');
    const texture=m.texture_ratio;row(photo,'Fidélité des textures',texture,'percent','Rapport entre les détails de la sortie et de la référence sur leur zone commune. 100 % signifie une énergie de détail comparable, pas une photo parfaite.','Objectif : 70 à 150 %',valid(texture)?texture>=.7&&texture<=1.5:null);
    max(photo,'Erreur photographique','heldout_loss',.85,'number','Erreur sur les références réelles cachées. Plus bas est préférable ; ce n’est pas un pourcentage.');
    min(photo,'Silhouette réelle','iou',.7,'percent','Recouvrement entre la silhouette générée et la cible réelle.');
    max(photo,'Erreur des couleurs','rgb_error',.18,'percent','Écart moyen des couleurs sur la zone commune.');
    const real=group('2. Angles sur des voitures réelles','Mesure sur des photos cachées dont l’angle a été annoté.');
    min(real,'Cibles annotées évaluées','real_angle_count',4,'count','Nombre de cibles de validation réellement comparées, pas le total des annotations.');
    min(real,'Familles évaluées','real_angle_groups',2,'count','Familles de véhicules indépendantes dans la validation.');
    min(real,'Angles réels corrects','real_angle_accuracy',.75,'percent','Part des cibles annotées dont la vue demandée ressemble davantage à la cible que toutes les vues éloignées comparées.');
    if(!valid(m.real_angle_accuracy)){const b=node('button','Renseigner les angles','secondary');b.onclick=()=>{$('filter').value='angles';mode='angles';offset=0;document.querySelector('[data-tab="references"]').click()};real.append(b)}
    const geo=group('3. Géométrie sur des véhicules fictifs','Exercices procéduraux avec angles connus. Ce sont des tests de géométrie, pas du photoréalisme.');
    min(geo,'Ordre des neuf vues','gallery_order',.8,'percent','Vérifie que les perspectives correspondent à leur ordre plutôt qu’à une permutation.');
    min(geo,'Correspondance des silhouettes','gallery_iou',.65,'percent','Recouvrement moyen des silhouettes des neuf caméras.');
    min(geo,'Vue du dessus','top_iou',.6,'percent','Recouvrement de la silhouette verticale.');
    min(geo,'Angles calibrés','pose_accuracy',.8,'percent','Vérifie que deux angles connus ne sont pas intervertis.');
    min(geo,'Comparaisons calibrées','pose_count',4,'count','Nombre de comparaisons utilisables.');
    const hr=group('4. Résolution 2K','Le raffinement augmente les pixels et apprend les détails ; il ne corrige pas à lui seul une mauvaise perspective.');
    min(hr,'Exercices 2K cumulés','hr_2k_steps',20,'count','Nombre historique de mises à jour du dernier étage 2048 px, pas un nombre de photos réussies.');
    min(hr,'Exercices 2K conjoints V11','joint_hr_2k_steps',20,'count','Les erreurs des zones 2K corrigent aussi le réseau qui a produit la base, sur des photos observées ou annotées.');
    min(hr,'Cibles 2K évaluées','hr_val_count',2,'count','Photographies natives 2K cachées avec un angle annoté, utilisées pour mesurer le raffinement.');
    min(hr,'Familles 2K évaluées','hr_val_groups',2,'count','Familles indépendantes évaluées en 2K.');
    row(hr,'Erreur de raffinement 2K',m.hr_loss,'number','Plus bas est préférable. Le modèle doit faire mieux que l’agrandissement sans apprentissage.',valid(m.hr_baseline)?'Interpolation seule : '+displayMetric(m.hr_baseline):'Comparaison à l’interpolation non mesurée',valid(m.hr_loss)&&valid(m.hr_baseline)?m.hr_loss<m.hr_baseline:null);
    const geometry=group('5. Apprentissage 3D indépendant','La 3D apprend indépendamment sur les formes fictives calibrées et sur des points natifs à 128³.');
    const mesh=s.mesh_calibration||{};
    row(geometry,'Exercices 3D cumulés',mesh.steps,'count','Huit exercices calibrés par cycle Photo non qualifié, quatre si qualifié.');
    row(geometry,'Paramètres du réseau 3D',mesh.parameters,'count','Nombre de coefficients neuronaux entraînables dans le modèle indépendant.');
    row(geometry,'Exercices natifs 128³',mesh.fine_steps,'count','Un nouveau véhicule procédural natif par cycle, jusqu’à 2 000 variantes puis rotation.');
    row(geometry,'Recouvrement 128³ échantillonné',mesh.fine_iou,'percent','Mesuré sur des points uniformes de quatre formes fictives distinctes, pas sur un scan réel. Dernier test : exercice '+(mesh.fine_validation_step??'—')+'.');
    row(geometry,'Exercices 3D avec professeurs',mesh.teacher_steps,'count','Apprentissage de la reconnaissance visuelle et de la profondeur relative, pas une vérité 3D.');
    row(geometry,'Recouvrement volumétrique fictif',mesh.validation_iou,'percent','Mesuré sur des formes procédurales réservées à la validation, pas sur les voitures réelles.');
    const teacher=group('6. Professeurs V13','Les modèles externes enseignent des caractéristiques visuelles et une profondeur relative ; ils ne génèrent pas les photos client.');
    const t=s.teachers||{};
    teacher.append(node('p',({IMPORTING:'Initialisation des bibliothèques',LOADING_DINO:'Chargement DINOv2',LOADING_DEPTH:'Chargement Depth Anything',SCANNING:'Vérification du corpus',LOADING:'Chargement des poids publics',ANALYSING:'Analyse des références sur CPU',READY:'Cache à jour',PAUSED:'En pause',DISK_LOW:'Espace disque insuffisant',UNAVAILABLE:'Indisponibles : entraînement local maintenu',STOPPED:'Arrêtés'})[t.phase]||'État non disponible','muted'));
    if(t.error)teacher.append(node('p','Erreur professeur : '+t.error+' · nouvelle tentative différée','muted'));
    row(teacher,'Photos analysées par les professeurs',t.cached,'count','Caches DINOv2 et Depth Anything V2 Small, réservés à l’entraînement.');
    row(teacher,'Exercices Photo avec professeurs',m.teacher_updates,'count','Nombre cumulé d’exercices dont les gradients utilisent les connaissances en cache.');
    row(teacher,'Variantes fictives enrichies disponibles',m.rich_designs,'count','Variantes déjà générées, non pas objectif de 2 000.');
    const extra=group('7. Autres contrôles avant la 3D','Critères complémentaires de la porte Photo.',true);
    min(extra,'Familles réelles évaluées','heldout_groups',2,'count','Familles indépendantes de validation.');
    min(extra,'Diversité des vues','diversity',.05,'number','Différence moyenne entre perspectives comparées.');
    max(extra,'Distance perceptuelle LPIPS','lpips',.25,'number','Plus bas est préférable ; évaluateur externe facultatif mais nécessaire à cette porte.');
    min(extra,'Similarité DINO','dino',.75,'number','Plus haut est préférable ; mesure de similarité des caractéristiques visuelles.');
    const turbo=group('8. Performances Turbo V16','Mesures du dernier cycle Photo terminé, hors validation et sauvegarde ; le lot maximum est mesuré, pas imposé.');
    row(turbo,'Exercices Photo / heure',m.turbo_examples_hour,'count','Débit réel mesuré sur la phase entraînement Photo.');
    row(turbo,'Lot GPU Photo maximal',m.turbo_photo_batch,'count','Jusqu’à quatre photos sans pose compatibles, selon la mémoire.');
    row(turbo,'Exercices Photo traités',m.turbo_photo_examples,'count','Exemples réels et calibrés du cycle.');
    row(turbo,'Mises à jour AdamW',m.turbo_photo_updates,'count','Un lot contribue à une seule mise à jour des poids.');
    row(turbo,'Durée entraînement Photo (s)',m.turbo_photo_seconds,'number','Hors validation, 3D et sauvegarde.');
    row(turbo,'Pic VRAM PyTorch (Mio)',m.turbo_peak_mib,'count','Mémoire allouée par PyTorch pendant la phase Photo, pas la VRAM totale du PC.');
    row(turbo,'Replis mémoire Photo',m.turbo_oom_retries,'count','Lots réduits avant mise à jour après saturation CUDA.');
    row(turbo,'Lecteurs CPU actuels',d.turbo_workers??m.turbo_workers,'count','Ajustés à la RAM disponible entre les cycles.');
    row(turbo,'File de préchargement actuelle',d.turbo_prefetch??m.turbo_prefetch,'count','Nombre maximal de références préparées à l’avance.');
    row(turbo,'Lot GPU 3D maximal',mesh.turbo_batch,'count','Jusqu’à huit exercices géométriques 32³ compatibles.');
    row(turbo,'Exercices 3D calibrés / heure',mesh.turbo_examples_hour,'count','Hors apprentissage 128³, validation et professeurs.');
    row(turbo,'Replis mémoire 3D',mesh.turbo_retries,'count','Nombre de réductions de lot du dernier cycle.');
    const corpus=group('9. Base de données','Volume du corpus et non qualité du réseau.',true);
    row(corpus,'Paramètres du réseau Photo',m.parameters,'count','Nombre de coefficients neuronaux entraînables dans le modèle Photo.');
    row(corpus,'Références disponibles',d.weak_photos,'count','Photographies utilisables au dernier cycle.');
    row(corpus,'Modèles et générations',d.weak_models,'count','Groupes de véhicules représentés dans le corpus.');
    row(corpus,'Photos de validation',d.weak_validation,'count','Références réservées à la validation.');
}
function renderPrograms(p){
    $('program-worker').textContent=!p.available?'Pilotage indisponible':p.worker_lock?'Verrou présent · '+(p.worker_mode||'inconnu'):'Aucun verrou de traitement';
    $('program-status').textContent=p.message||'Aucune commande';
    const blocked=!p.available||p.busy||programSubmitting;
    document.querySelectorAll('[data-program]').forEach(b=>{
        const a=b.dataset.program;
        b.disabled=blocked||((a==='start'||a==='update')&&p.worker_lock)||(a==='stop'&&!p.worker_lock)||((a==='stop'||a==='restart'||a==='update_restart')&&p.worker_lock&&p.worker_mode!=='train');
    });
    if(p.busy||programSubmitting){$('pause-training').disabled=true;$('resume-training').disabled=true}
    else if(snapshot){$('pause-training').disabled=snapshot.pause_requested||!p.worker_lock;$('resume-training').disabled=!snapshot.pause_requested||!p.worker_lock}
}
const confirmations={
    start:'Démarrer l’apprentissage ColorShift ?',
    stop:'Arrêter l’apprentissage après la sauvegarde du cycle en cours ?',
    restart:'Arrêter après sauvegarde puis relancer l’apprentissage ?',
    update:'Récupérer la dernière version de la branche main ?',
    update_restart:'Arrêter après sauvegarde, mettre à jour depuis GitHub et relancer ?'
};
document.querySelectorAll('[data-program]').forEach(b=>b.onclick=()=>safe(async()=>{
    const action=b.dataset.program;
    if(programSubmitting||!confirm(confirmations[action]))return;
    programSubmitting=true;renderPrograms(snapshot?.programs||{});
    try{
        const p=await request('/api/program',{action});
        notice('Commande transmise. Le résultat apparaît dans Programmes Windows.');
        if(snapshot)snapshot.programs=p;
        renderPrograms(p);
    }finally{programSubmitting=false;renderPrograms(snapshot?.programs||{})}
}));
const reasons=[['incomplete','Véhicule incomplet'],['wrong_model','Mauvais modèle'],['bad_mask','Mauvais détourage'],['blurry','Photo floue'],['multiple_vehicles','Plusieurs véhicules'],['other','Autre']];
async function decision(id,value,reason,buttons){
    for(const b of buttons)b.disabled=true;
    try{await request('/api/review',{id,decision:value,reason});notice(value==='rejected'?'Exclusion enregistrée pour le prochain cycle.':'Décision enregistrée.');await refs()}catch(e){notice(e.message)}finally{for(const b of buttons)b.disabled=false}
}
function reference(r){
    const card=node('article',undefined,'ref');
    card.append(node('h3',r.group),node('p',r.title,'muted'),node('p',r.resolution+' px · '+r.split+' · '+(r.provider||'Source inconnue'),'muted'));
    const pair=node('div',undefined,'photo-pair');
    for(const [label,query] of [['Détourage',''],['Original','?original=1']]){
        const fig=node('figure'),im=node('img');im.loading='lazy';im.alt=label+' de '+r.group;im.src='/api/thumb/'+encodeURIComponent(r.id)+query;fig.append(im,node('figcaption',label));pair.append(fig)
    }
    card.append(pair,node('p',(r.author||'')+' · '+(r.license||'')+' · '+r.decision,'muted'));
    if(r.decision_source==='cfv')card.append(node('p','Avis automatique CFV · '+(r.reason||'')+' · modifiable','muted'));
    if(r.angle_source==='cfv')card.append(node('p','Angle estimé CFV : '+(angleOptions.find(o=>o.index===r.cfv_angle)?.label||'')+(r.split==='train'?' · utilisé en apprentissage':' · à confirmer manuellement pour la validation'),'muted'));
    if(r.source_page){const a=node('a','Source Wikimedia');a.href=r.source_page;a.target='_blank';a.rel='noopener noreferrer';card.append(a)}
    const select=node('select');select.setAttribute('aria-label','Motif de rejet');
    for(const [value,label] of reasons){const o=node('option',label);o.value=value;select.append(o)}
    card.append(select);
    const angleSelect=node('select');angleSelect.setAttribute('aria-label','Angle réel de la référence');
    const unknown=node('option','Angle inconnu');unknown.value='';angleSelect.append(unknown);
    for(const opt of angleOptions){const o=node('option',opt.label);o.value=String(opt.index);angleSelect.append(o)}
    const initialAngle=r.angle_index??r.cfv_angle;
    angleSelect.value=initialAngle==null?'':String(initialAngle);
    const angleSave=node('button','Enregistrer l’angle','secondary');angleSave.disabled=r.decision==='rejected'||r.mask_review==='REJECTED';
    angleSave.onclick=()=>safe(async()=>{angleSave.disabled=true;try{const value=angleSelect.value===''?null:Number(angleSelect.value);await request('/api/angle-label',{id:r.id,angle:value});notice('Angle enregistré : prochain cycle.');if(mode==='angles')await refs();}finally{angleSave.disabled=false}});
    card.append(node('p','Angle de prise de vue · côté du véhicule','muted'),angleSelect,angleSave);
    const actions=node('div',undefined,'actions'),yes=node('button','Accepter','accept'),no=node('button','Refuser','danger'),undo=node('button','Annuler l’avis','secondary');
    const buttons=[yes,no,undo];yes.onclick=()=>decision(r.id,'accepted','',buttons);no.onclick=()=>decision(r.id,'rejected',select.value,buttons);undo.onclick=()=>decision(r.id,'pending','',buttons);
    actions.append(yes,no);if(r.decision!=='pending')actions.append(undo);card.append(actions);return card
}
async function acceptPending(group){
    if(!confirm(group?'Accepter toutes les photos en attente de ce dossier ?':'Accepter toutes les références actuellement en attente ? Les refus existants seront conservés.'))return;
    const r=await request('/api/accept-pending',{confirm:true,...(group?{group}:{})});
    notice(r.accepted+' référence(s) acceptée(s)');offset=0;await refs()
}
function groupCard(g){
    const card=node('article',undefined,'ref');
    card.append(node('h3',g.group),node('p',g.total+' photo(s) · '+g.pending+' en attente','muted'));
    if(g.pending){const yes=node('button','Accepter le dossier','accept');yes.onclick=()=>safe(()=>acceptPending(g.group));card.append(yes)}
    const details=node('details');details.append(node('summary','Afficher toutes les photos du dossier'));
    for(const r of g.items)details.append(reference(r));
    const choose=node('button','Utiliser pour les 9 vues','secondary');choose.onclick=()=>safe(async()=>{await selectPreview('group',g.group)});card.append(choose);
    card.append(details);return card
}
function pilotCard(r,options,i){
    const c=node('article',undefined,'ref');
    c.append(node('h3',(i+1)+' · '+r.group),node('p',r.title,'muted'));
    const pair=node('div',undefined,'photo-pair');
    for(const [label,query] of [['Original','?original=1'],['Détourage','']]){
        const fig=node('figure'),im=node('img');im.loading='lazy';im.alt=label+' de '+r.group;im.src='/api/thumb/'+encodeURIComponent(r.id)+query;fig.append(im,node('figcaption',label));pair.append(fig)
    }
    const names=Object.fromEntries(options.map(o=>[o.index,o.label]));
    const decisions={accepted:'Accepter',rejected:'Refuser',pending:'À contrôler',waiting:'Analyse en attente'};
    const why={basic_quality_pass:'Contrôles techniques passés ; obstruction non vérifiée',snow_obstruction:'Neige signalée dans le titre',low_resolution:'Résolution native insuffisante',uncertain_mask:'Détourage incertain',not_analysed:'Aucun avis IA pour le moment',complete:'Véhicule complet et qualité jugée suffisante',incomplete:'Véhicule potentiellement coupé',multiple_vehicles:'Véhicules superposés ou gênants',detail_or_interior:'Détail ou intérieur',blurry_or_obscured:'Flou ou obstruction',not_real_photo:'Photo réelle incertaine',uncertain_quality:'Qualité incertaine',reference_changed:'Référence modifiée'};
    c.append(pair,node('h3','Proposition IA : '+(decisions[r.decision]||'Inconnue')),node('p',why[r.reason]||r.reason,'muted'));
    c.append(node('p','Angle : '+(r.decision==='waiting'?'Non analysé':r.decision==='rejected'?'Non applicable':names[r.angle]||'Incertain après analyse'),r.angle==null?'muted':''));
    if(r.angle==null&&r.decision!=='rejected'&&r.candidate_angle!=null)c.append(node('p','Meilleure hypothèse non retenue : '+names[r.candidate_angle],'muted'));
    if(typeof r.orientation_score==='number')c.append(node('p','Score orientation CFV : '+fmt(r.orientation_score)+' (non calibré)','muted'));
    if(typeof r.mirror_agrees==='boolean')c.append(node('p','Test miroir : '+(r.mirror_agrees?'cohérent':'désaccord')+' · marge '+fmt(r.angle_margin)+' (non calibrée)','muted'));
    if(r.manual_angle!=null)c.append(node('p','Angle humain déjà enregistré : '+names[r.manual_angle],'muted'));
    c.append(node('p','Avis actuel : '+(decisions[r.manual_decision]||'En attente')+' · aucune modification appliquée','muted'));
    return c
}
async function refs(){
    const pilot=mode==='pilot';
    $('accept-all').hidden=pilot;$('prev-page').hidden=pilot;$('next-page').hidden=pilot;
    if(pilot){
        const r=await request('/api/reference-pilot');pilotPending=['NOT_STARTED','SCANNING','IMPORTING','DOWNLOADING','DOWNLOAD_BACKBONE','LOADING','CFV_FEATURES','CFV_TRAINING','ANALYSING','ERROR'].includes(r.phase);
        const phase={NOT_STARTED:'À lancer avec le moteur',SCANNING:'Lecture du corpus',IMPORTING:'Initialisation des bibliothèques',DOWNLOADING:'Téléchargement CFV',DOWNLOAD_BACKBONE:'Téléchargement DINOv2',CFV_FEATURES:'Préparation des caractéristiques CFV',CFV_TRAINING:'Entraînement orientation CFV',LOADING:'Chargement du professeur en mémoire',ANALYSING:'Analyse en cours',READY:'Test terminé · aucune décision appliquée',PAUSED:'Interrompu · reprise au prochain démarrage',NO_REFERENCES:'Aucune référence admissible',ERROR:'Test indisponible'};
        $('ref-count').textContent=(phase[r.phase]||r.phase)+' · '+r.items.length+' / '+(r.total||15)+' photos'+(['DOWNLOADING','DOWNLOAD_BACKBONE','CFV_FEATURES','CFV_TRAINING','LOADING'].includes(r.phase)?' · '+r.current_file+(r.files_total?' · '+r.files_done+' / '+r.files_total:''):'')+(r.error?' · '+r.error:'');
        $('ref-list').replaceChildren(node('p','Car Full View · pilote historique de 15 photos. Le déploiement approuvé est visible dans les autres filtres. Huit angles horizontaux ; le dessus reste à confirmer.','muted'),...(r.cfv_metrics&&typeof r.cfv_metrics.accuracy==='number'?[node('p','Test CFV sur véhicules distincts : '+fmt(r.cfv_metrics.accuracy*100)+' % · seuil '+(r.cfv_metrics.qualified?'atteint':'non atteint'),'muted')]:[]),...[...r.items,...(r.waiting||[])].map((item,i)=>pilotCard(item,r.angle_options,i)));
        return
    }
    const r=await request('/api/reference-groups?offset='+offset+'&mode='+encodeURIComponent(mode));
    if(offset>0&&!r.items.length){offset=Math.max(0,offset-10);return refs()}
    angleOptions=r.angle_options||[];
    const c=r.cfv||{};
    const cfvPhase={WAITING_MODEL:'En attente du modèle',DOWNLOAD_BACKBONE:'Téléchargement DINOv2',LOADING:'Chargement',SCANNING:'Vérification',ANALYSING:'Analyse',READY:'À jour',ERROR:'Erreur',STOPPED:'Arrêté',DISK_LOW:'Disque insuffisant'};
    $('ref-count').textContent=r.total+' dossier(s) · page '+(Math.floor(offset/10)+1)+(c.phase?' · CFV : '+(cfvPhase[c.phase]||c.phase)+(typeof c.total==='number'?' · '+c.cached+'/'+c.total+' traitées':'')+(c.current_file&&['LOADING','DOWNLOAD_BACKBONE','SCANNING'].includes(c.phase)?' · '+c.current_file:'')+(c.error?' · '+c.error:''):'');
    const summary=typeof c.total==='number'?node('p','CFV : '+(c.angles||0)+' angles estimés · '+(c.accepted||0)+' avis techniques positifs · '+(c.rejected||0)+' exclusions proposées · '+(c.pending||0)+' avis incertains. Les décisions humaines restent prioritaires.','muted'):null;
    $('ref-list').replaceChildren(...(summary?[summary]:[]),...r.items.map(groupCard));
    $('prev-page').disabled=offset===0;$('next-page').disabled=offset+10>=r.total
}

async function loadPreviewChoice(){
    const data=await request('/api/preview-choice');previewOptions=data.options||[];previewPending=data.pending;
    const r=data.result||{},q=data.request||{};
    $('preview-current').textContent=r.group?'Affiché : '+r.group+(r.cycle?' · cycle '+r.cycle:''):'Référence actuelle non identifiée';
    $('preview-request').textContent=data.pending?'Choix enregistré : '+(q.group|| (q.mode==='next'?'autre référence':'rotation automatique'))+' · prochain cycle':r.state==='unavailable'?'Choix indisponible : aperçu automatique utilisé.':r.mode==='group'||r.mode==='next'?'Référence sélectionnée':'Rotation automatique';
    filterPreviewOptions();
}
function filterPreviewOptions(){
    const select=$('preview-model'),old=select.value;
    const norm=s=>s.toLowerCase().replace(/[^a-z0-9]/g,'');const query=norm($('preview-search').value);
    const options=previewOptions.filter(x=>norm(x.group).includes(query));
    select.replaceChildren(...options.map(x=>{const o=node('option',x.group+' · '+x.count+' photo(s)');o.value=x.group;return o}));
    if(options.some(x=>x.group===old))select.value=old;
    $('preview-select').disabled=!options.length;
}
async function selectPreview(mode,group){
    await request('/api/preview-choice',{mode,...(group?{group}:{})});
    await loadPreviewChoice();notice('Choix transmis au moteur pour le prochain aperçu.');
}
async function gallery(){
    await loadPreviewChoice();
    const g=await request('/api/gallery');gallerySnapshot=g;$('view-grid').replaceChildren();
    $('gallery-state').textContent=g.views.length?g.views.length+' vues disponibles'+(g.views.length===20?' (ancien aperçu)':'')+'. Touchez une vue pour la sélectionner.':'Aucune galerie complète disponible.';
    $('view').max=g.views.length||9;if(Number($('view').value)>Number($('view').max))$('view').value=1;
    for(const v of g.views){const b=node('button',undefined,'view-card');const im=node('img');im.alt=v.label;im.src=v.image;im.loading='lazy';b.append(im,node('span',v.label));b.onclick=()=>{$('view').value=v.view;document.querySelectorAll('.view-card').forEach(n=>n.classList.toggle('selected',n===b));notice('Vue '+v.view+' sélectionnée')};$('view-grid').append(b)}
}
async function safe(fn){try{await fn()}catch(e){notice(e.message);if(signedIn)$('connection').textContent='Connexion à vérifier'}}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>safe(async()=>{
    active=b.dataset.tab;for(const id of ['dashboard','references','gallery'])$(id).hidden=id!==active;
    document.querySelectorAll('nav button').forEach(n=>n.setAttribute('aria-selected',String(n===b)));
    if(active==='references')await refs();else {await status();if(active==='gallery')await gallery()}
}));
$('login-form').onsubmit=e=>{e.preventDefault();safe(async()=>{await request('/api/login',{password:$('password').value});$('password').value='';await status();notice('Connexion établie')})};
$('pause-training').onclick=()=>safe(async()=>{await request('/api/control',{action:'pause'});await status();notice('Pause demandée à la fin du cycle')});
$('resume-training').onclick=()=>safe(async()=>{await request('/api/control',{action:'resume'});await status();notice('Reprise autorisée')});
$('refresh-status').onclick=()=>safe(status);$('refresh-refs').onclick=()=>safe(refs);
$('accept-all').onclick=()=>safe(()=>acceptPending());
function openPilot(){mode='pilot';offset=0;$('filter').value='pilot';document.querySelector('[data-tab="references"]').click()}
if($('open-pilot'))$('open-pilot').onclick=openPilot;
if($('gallery-pilot'))$('gallery-pilot').onclick=openPilot;
$('filter').onchange=()=>{mode=$('filter').value;offset=0;safe(refs)};
$('prev-page').onclick=()=>{offset=Math.max(0,offset-10);safe(refs)};
$('next-page').onclick=()=>{offset+=10;safe(refs)};
$('preview-search').oninput=filterPreviewOptions;
$('preview-select').onclick=()=>safe(()=>selectPreview('group',$('preview-model').value));
$('preview-next').onclick=()=>safe(()=>selectPreview('next'));
$('preview-auto').onclick=()=>safe(()=>selectPreview('auto'));
$('refresh-gallery').onclick=()=>safe(async()=>{await status();await gallery()});
$('feedback-form').onsubmit=e=>{e.preventDefault();safe(async()=>{
    if(!gallerySnapshot?.preview_id||!gallerySnapshot.views.length)throw Error('Galerie indisponible');
    await request('/api/feedback',{preview_id:gallerySnapshot.preview_id,view:Number($('view').value),reason:$('view-reason').value});notice('Signalement enregistré localement')
})};
$('logout').onclick=()=>safe(async()=>{await request('/api/logout',{});showLogin();notice('Déconnecté')});
safe(status);
setInterval(()=>{if(signedIn&&!document.hidden&&!busy&&!programSubmitting){
    if(active==='dashboard'){busy=true;safe(status).finally(()=>{busy=false})}
    else if(active==='references'&&mode==='pilot'&&pilotPending){busy=true;safe(refs).finally(()=>{busy=false})}
    else if(active==='gallery'&&previewPending){busy=true;safe(async()=>{await loadPreviewChoice();if(!previewPending){await status();await gallery()}}).finally(()=>{busy=false})}
}},4000);
