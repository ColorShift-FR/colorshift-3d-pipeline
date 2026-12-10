'use strict';
const $=id=>document.getElementById(id);
let offset=0,mode='pending',snapshot=null,gallerySnapshot=null,active='dashboard',busy=false,signedIn=false,programSubmitting=false;
let previewOptions=[],previewPending=false,angleOptions=[];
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
    $('updated').textContent='Dernière mesure : '+(s.updated||'—')+' UTC'+(s.age===null?'':' · il y a '+Math.round(s.age/60)+' min');
    $('pause-state').textContent=s.pause_requested?'Pause demandée (après sauvegarde)':'Aucune pause demandée';$('pause-training').disabled=s.pause_requested;$('resume-training').disabled=!s.pause_requested;
    renderPrograms(s.programs||{});
    $('mesh').textContent=d.photo_gate==='PASSED'?'Porte Photo franchie · vérifier le résultat 3D': 'En attente de validation Photo';
    $('open-2k').hidden=!s.has_2k;$('download-mesh').hidden=!s.has_mesh;
    $('metrics').replaceChildren();
    for(const [label,value] of [['Références',fmt(d.weak_photos)],['Modèles',fmt(d.weak_models)],['Exercices 2K',fmt(d.photo_hr_2k_steps??m.hr_2k_steps)],['Angles synthétiques',pct(m.pose_accuracy)],['Ordre des 9 vues (synth.)',pct(m.gallery_order)],['Silhouettes 9 vues (synth.)',pct(m.gallery_iou)],['Dessus (synth.)',pct(m.top_iou)],['Angles réels annotés (validation)',fmt(m.real_angle_count)],['Angles réels corrects',pct(m.real_angle_accuracy)],['Détail',fmt(m.detail)],['Textures',pct(m.texture_ratio)],['Perte 2K',fmt(m.hr_loss)],['Perte photo',fmt(m.heldout_loss)],['Validation',pct(m.passed_fraction)]]){
        const el=node('div',undefined,'metric');el.append(node('span',label,'muted'),node('strong',value));$('metrics').append(el)
    }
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
    if(r.source_page){const a=node('a','Source Wikimedia');a.href=r.source_page;a.target='_blank';a.rel='noopener noreferrer';card.append(a)}
    const select=node('select');select.setAttribute('aria-label','Motif de rejet');
    for(const [value,label] of reasons){const o=node('option',label);o.value=value;select.append(o)}
    card.append(select);
    const angleSelect=node('select');angleSelect.setAttribute('aria-label','Angle réel de la référence');
    const unknown=node('option','Angle inconnu');unknown.value='';angleSelect.append(unknown);
    for(const opt of angleOptions){const o=node('option',opt.label);o.value=String(opt.index);angleSelect.append(o)}
    angleSelect.value=r.angle_index===null||r.angle_index===undefined?'':String(r.angle_index);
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
async function refs(){
    const r=await request('/api/reference-groups?offset='+offset+'&mode='+encodeURIComponent(mode));
    if(offset>0&&!r.items.length){offset=Math.max(0,offset-10);return refs()}
    angleOptions=r.angle_options||[];
    $('ref-count').textContent=r.total+' dossier(s) · page '+(Math.floor(offset/10)+1);
    $('ref-list').replaceChildren(...r.items.map(groupCard));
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
    else if(active==='gallery'&&previewPending){busy=true;safe(async()=>{await loadPreviewChoice();if(!previewPending){await status();await gallery()}}).finally(()=>{busy=false})}
}},4000);
