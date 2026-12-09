# Photo V5 — procédure active

Même dépôt et trois commandes Windows. Arrêter le worker avant MISE_A_JOUR.bat puis ENTRAINER.bat. Aucun nouveau dépôt, aucune dépendance 3DRealCar, aucun générateur préentraîné. Photos et index CarImages existants réutilisés ; nouveaux poids sous local/v5-weights. V4 conservée dans ses fichiers et checkpoints, mais n'est plus utilisée par défaut.

- Photo : encodeur spatial par référence, attention conditionnée par caméra, injection explicite de la pose, décodeur et raffinement natif 256 × 256 RGBA. RGB véhicule, contours multi-échelles, contraste, silhouette auxiliaire et différences entre angles calibrés. Connexion résiduelle des détails spatiaux pondérés par caméra et pénalité des gradients intérieurs. LPIPS-Alex et DINOv2-small peuvent être activés comme évaluateurs gelés (jamais comme générateurs). Pas de GAN ni de 512 px à ce stade : les cibles réelles disponibles sont limitées à 128/256 px. Pas de promesse de photoréalisme.
- Références : 1 à 5 pour exercices d'entraînement ; 2 à 5 pour génération. Fond neutralisé via segmentation d’instance Mask R-CNN, non générative. Cibles réelles exclues des entrées quand au moins trois photos de la même génération catalogue sont disponibles (deux références distinctes minimum) ; cela ne prouve ni même exemplaire ni pose. L'auto-reconstruction visible est explicitement distincte et reste utilisée en complément pour conserver les couleurs et textures propres à une photo. Elle ne sert jamais de validation cachée. Les anciens masques 128 px restent des cibles 128 ; nouveaux masques 256 px. Corpus procédural existant en 128 px utilisé pour angles réellement calibrés, sans prétendre qu'il est photographique.
- Validation Photo indépendante de la 3D, checkpoint de travail à chaque cycle et meilleur candidat évalué sur les mêmes exercices exclus. Les pertes réelles comparent la meilleure vue estimée, pas une caméra mesurée. La collecte priorise les paires de validation. Anti-collapse sur diversité, détails RGB intérieurs par vue et cadrage. La porte évalue le décodeur natif 256 et les seuls exercices réels exclus, pas le mélange avec les rendus procéduraux. Trois exercices réels par exercice synthétique quand des photos existent.
- 3D suspendue jusqu'à au moins deux groupes de validation avec cible exclue, perte <= 0,85, au moins 80 % des exercices passant la porte Photo, diversité >= 0,035 et détail >= 0,015, IoU >= 0,70, erreur RGB <= 0,18, ratio de texture entre 0,5 et 2, LPIPS <= 0,25 et similarité DINO >= 0,75. Seuils expérimentaux, moyennes sur cibles réelles exclues à pose estimée, pas de certification d'identité. Les anciens rapports et poids 3D doivent être revalidés avec la nouvelle porte. Adaptation uniquement sur vues générées passant le contrôle individuel et cibles d'occupation procédurales. Vérification sur validation procédurale avant sauvegarde de la 3D. La 3D conserve un checkpoint de travail pour progresser même lorsque le candidat n'est pas encore admissible ; elle peut continuer l'adaptation sur la Photo retenue sans exiger une nouvelle promotion Photo. DEMARRER.bat vérifie aussi la porte Photo et la concordance du cycle des poids 3D ; sinon conserve les vingt vues et bloque le GLB. Les sorties restent non qualifiées.
- Atelier local : références réellement utilisées, 20 sorties, cible exclue si disponible, et 3D seulement si autorisée. Les statistiques agrégées seules sont transmises à GitHub.

## Filtre V6 : références propres

Le collecteur utilise Mask R-CNN COCO V1 pour isoler le véhicule détecté, sans retour automatique à GrabCut. Les poids publics de segmentation sont téléchargés au premier usage si absents. Les anciens masques sont exclus de l’apprentissage jusqu’à leur révision locale (jusqu’à 12 par cycle) ; les originaux et anciens masques restent conservés. Une segmentation incertaine peut être rejetée. Les poids Photo existants restent compatibles, mais la validation Photo/3D doit être renouvelée. L’atelier distingue un meilleur candidat non validé d’une Photo validée expérimentalement, et une 3D suspendue d’une reconstruction vide. La segmentation ne résout pas à elle seule l’effondrement des vues.

## Activer les pertes perceptuelles (Windows, invite de commandes)

Après arrêt et synchronisation, depuis la racine du dépôt :

```bat
.venv\Scripts\python.exe -m pip install lpips transformers
set COLORSHIFT_PERCEPTUAL=1
ENTRAINER.bat
```

Le premier lancement peut télécharger les poids publics de LPIPS/AlexNet et DINOv2-small et nécessite de la mémoire GPU supplémentaire. Les paramètres de ces réseaux restent gelés ; seul ColorShift apprend. Sans activation, l'apprentissage RGB continue mais la nouvelle porte 3D reste bloquée (aucune métrique perceptuelle inventée). En cas d'erreur avec activation, le programme s'arrête explicitement. Les poids ColorShift V5 existants restent compatibles, sans réinitialisation de l'architecture. Les seuils restent à calibrer sur des vues réelles appariées du même véhicule, avec poses connues. Le 512 px est reporté jusqu'à la disponibilité de cibles natives adaptées.

Test local après installation des dépendances du projet :

```bat
.venv\Scripts\python.exe -m unittest discover -s moteur\neural_tests -p test_photo_v5.py
```

## Documentation historique V4 (non active)

> Organisation actuelle : trois commandes principales à la racine ; les scripts, tests, outils et composants IA se trouvent dans `moteur/`. Les chemins techniques `scripts/`, `photo/`, `model3d/`, `profiles/`, etc. sont relatifs à ce dossier. Les données `local/` et `source/` restent à leurs emplacements historiques. Voir [le README principal](../README.md).

# ColorShift V4 — procédure active

Le projet utilise des réseaux PyTorch propres, initialisés de zéro. Aucun moteur génératif tiers, aucun abonnement. Le détecteur Torchvision préentraîné est réservé au filtrage non génératif. Les anciens poids sont conservés dans local/, indépendamment de la V4.

## Commandes

| Commande | Fonction |
|---|---|
| MISE_A_JOUR.bat | Récupérer la dernière version |
| moteur/outils/CARIMAGES.bat | Index gratuit, recherche de photos, association facultative à un exemple TRAIN identifié |
| moteur/outils/PREPARER_3DREALCAR.bat | Facultatif : préparer les anciens scans, hors du mode autonome |
| moteur/outils/AJOUTER_DONNEES.bat | Préparer un OBJ/GLB autorisé et identifié |
| ENTRAINER.bat | Collecte aléatoire de photos et apprentissage autonome des deux IA, sans 3DRealCar |
| DEMARRER.bat | 2 ou 4 photos principales, jusqu'à 5 références au total, 20 vues → brouillon 3D |
| moteur/outils/ARRETER.bat | Arrêter le worker |
| moteur/outils/DIAGNOSTIC_3DREALCAR.bat | Lire les erreurs locales de préparation |

## Références gratuites

CarImages publie un manifeste de métadonnées, pas une banque d'images incluse. Snapshot épinglé affd7bfeb2ac3a46b0122a372eedc02da37cc392 (https://huggingface.co/datasets/carimages/carimages-rights), DOI https://doi.org/10.5281/zenodo.21683771. Import dans local/carimages/index.sqlite. Filtre CC0 et CC BY explicites, pas de SA/NC/ND ni licence inconnue. Recherche par groupe de catalogue (marque/modèle/génération), jusqu'à 12 candidates et 4 confirmées par requête. Licences et restrictions Commons revérifiées, netteté et détecteur automobile, dédoublonnage, validation du modèle exact et des droits tiers. Attribution et hash conservés localement. Pas de restauration des photos supprimées de l'ancien catalogue. CarAPI gratuit (https://github.com/trustcarinfo/carapi) en secours facultatif ; utilise l'identifiant Wikidata renvoyé pour obtenir une photo P18 actuelle et vérifier sa licence Commons. Ce n'est pas nécessairement la même photo que son cache ; un seul angle non garanti. Aucun angle inventé.

moteur/outils/CARIMAGES.bat permet aussi d'associer jusqu'à 4 références réelles confirmées à un exemple TRAIN nommé et vérifié. Elles deviennent des entrées supplémentaires à angle inconnu, avec leur provenance, et non des cibles multivues. Les scans anonymes ne sont jamais associés automatiquement à un nom. Les images en ligne non appariées ne sont pas assimilées à une vérité géométrique.

## Apprentissage autonome (actif par défaut)

ENTRAINER.bat lance cs_v4_auto.py. Aucun corpus 3DRealCar nécessaire ; les 96 scans et les poids historiques sont laissés intacts. Le manifeste CarImages déjà importé est réutilisé. Chaque tour tire au hasard des groupes marque/modèle, au maximum 24 candidates (jusqu'à 3 d'une génération par sélection) et 8 nouvelles photos retenues par défaut. Les générations d'un même modèle restent dans une seule partition train/validation/test. Les licences CC0/CC BY et les restrictions Commons sont revérifiées ; les rejets et suppressions de l'ancienne bibliothèque sont respectés. Filtre local non génératif, rejet des personnes détectées, masque de premier plan approximatif par GrabCut, dédoublonnage, empreintes et attributions. Les photos ne sont pas qualifiées automatiquement comme une variante exacte. La licence du photographe ne certifie pas tous les droits de tiers ; les plaques, personnes non détectées et autres éléments privés peuvent subsister. Aucune publication automatique. Cache local distinct, maximum 6000 références, arrêt si moins de 5 Gio libres. Temporisation réseau et respect des 429/503 ; aucun appel payant.

Les photos réelles n'ont pas de caméra connue. La Photo V4 apprend à reproduire l'apparence visible sur une vue estimée parmi ses vingt sorties ; l'IA 3D reçoit les vingt vues et apprend faiblement par projection différentiable de son occupation sur la silhouette réelle approximative. Ce sont des objectifs de supervision faible, sans cotes métriques ni vérité 3D. Les angles choisis par comparaison sont des hypothèses. Les autres vues ne sont jamais traitées comme des cibles photographiques réelles. Pour ancrer l'apprentissage, ColorShift crée automatiquement 60 formes automobiles procédurales originales et leurs 24 rendus calibrés/occupations 32³ ; elles sont explicitement fictives. Initialisation de zéro, 8 époques Photo/3D puis adaptation initiale par défaut. Les cycles suivants alternent replay calibré et nouvelles photos réelles. Comparaison sur groupes de validation distincts : une paire n'est promue que si les pertes faibles réelles progressent sans dégrader fortement le prior. La validation ne certifie ni les vues cachées ni la fidélité aux modèles commerciaux. Aucun modèle génératif externe.

Lancement continu par défaut jusqu'à moteur/outils/ARRETER.bat, reprise de la paire conservée au redémarrage, nouveaux essais au fil du catalogue. Minimum deux groupes réels d'entraînement et deux de validation pour modifier les poids par photos. La première paire peut n'être entraînée que sur le prior : elle est signalée comme telle. Poids sous local/v4-auto-weights, photos sous local/carimages/learning-cache, suivi agrégé issue 6 ; jamais de fichiers/identités/logs bruts envoyés. Les scores sur 100 du mode autonome concernent le prior procédural ; les pertes visibles réelles restent distinctes. En mode CLI fini, --cycles N ; --bootstrap-epochs N règle l'initialisation. Si l'utilisateur souhaite ultérieurement un apprentissage apparié avec de vrais maillages, cs_v4_train.py reste disponible séparément. DEMARRER.bat privilégie la paire autonome valide, sans inventaire des scans.

## Génération et contrôle

Choisir 2 photos avant/arrière, ou 4 avant/arrière/gauche/droite. Total maximal, références gratuites comprises : 5. Le mode base gratuite nécessite au moins 2 références confirmées ; aucun angle garanti. Les références secondaires ne remplacent pas automatiquement un modèle exact. Vingt images RGBA natives 128 × 128, mêmes conventions de caméra que le corpus. Contrôles de silhouette, cadrage, diversité minimale, puis réseau d'occupation et vérification de projection (seuils provisoires IoU minimum .42 / moyenne .60). En cas de rejet, les images sont conservées pour diagnostic ; aucun GLB accepté. La cohérence interne n'est pas une preuve de ressemblance réelle. Le GLB reste brouillon non qualifié, sans cotes indépendantes ni matériaux/pivots segmentés. Rendus 1024 px uniquement dans le mode CLI --render-exact depuis un maillage identifié et vérifié, distinct de la génération neuronale. Les anciennes documentations et scripts remplacés restent récupérables dans l'historique Git ; le banc de qualification historique est conservé séparément.

## Atelier visuel local
Le navigateur s'ouvre au lancement de l'entraînement. `local/apprentissage/index.html` est remplacé atomiquement après une époque Photo initiale, une époque d'adaptation 3D et chaque cycle (candidat accepté/rejeté ou collecte sans modification). `moteur/outils/VOIR_ENTRAINEMENT.bat` le rouvre, sans interrompre le worker. Le navigateur recharge toutes les 30 secondes (suspension possible). Les entrées affichées sont les tenseurs RGB donnés au réseau ; 20 sorties réelles, maillage extrait de la sortie 32³ de la seconde IA, affichage local tournable et brouillon GLB si une surface existe. Aucun maillage inventé si la sortie est vide. Le rendu peut être médiocre ; les candidats rejetés sont explicitement signalés et ne remplacent pas les poids conservés. Une génération de catalogue n'identifie pas un exemplaire exact, les images complémentaires sont faibles. Le réseau conserve son architecture et les anciens checkpoints sont compatibles. Ne mettre à jour le code local qu'après arrêt du worker ; le code publié sur GitHub n'interrompt pas un entraînement en cours.

## Filtre d’apprentissage V2
Le filtrage autonome utilise des seuils moins sévères que le nettoyage destructif : confiance 0,50, voiture visible même décentrée et occupant au moins 5,5 % de la photo, tolérance accrue au flou, à l’exposition, aux arrière-plans et aux petits véhicules secondaires. Le masque GrabCut est élargi et accepte des silhouettes moins parfaites, mais jamais une boîte inventée en guise de silhouette. Les droits, exclusions utilisateur, personnes détectées et voitures coupées restent contrôlés. Les anciens rejets automatiques sont réexaminés une fois, les références acquises restent conservées. Les motifs de rejet sont affichés et enregistrés dans local/v4-auto/collection-diagnostic.json. Le nettoyage destructif conserve ses seuils historiques. Aucun changement de poids ni de limite des cinq références.

## Correction des URL Wikimedia
Normalisation des URL HTTP et relatives au protocole uniquement sur les domaines Wikimedia autorisés, téléchargement HTTPS exclusivement. Si la miniature n'est pas utilisable, l'original HTTPS vérifié est utilisé dans la limite de taille. Le lien de provenance peut être reconstruit à partir du pageid fourni par l'API Commons. Les redirections hors domaine sont refusées avant la requête ; les motifs de refus distinguent l'origine de la miniature et celle de l'original. Les rejets automatiques précédents sont réexaminés une fois (filtre V3), sans restaurer les exclusions manuelles. Aucun changement de licence, de poids ni de seuil de qualité.

## Filtre d’apprentissage V4 (formats et détection)
Accepte les images statiques JPEG, PNG, WebP et AVIF si Pillow sait effectivement les décoder. L'extension du cache correspond au format réel et les octets source sont conservés. Les images animées et formats non pris en charge restent rejetés ; le diagnostic précise le format. Deux boîtes de détection presque identiques (IoU ≥ 0,70) ne comptent plus comme deux voitures en mode apprentissage. Les véhicules distincts significatifs, personnes détectées et voitures coupées restent filtrés. Les rejets automatiques sont réexaminés une fois, les exclusions utilisateur et les références retenues sont conservées. Les seuils de nettoyage destructif ne changent pas.

## Collecte ciblée V5
Tant qu'il manque deux groupes distincts de validation ou d'entraînement, le collecteur tire prioritairement des modèles encore absents de la partition concernée. Les partitions ne changent pas. Une photo contenant une personne hors du cadrage automobile élargi peut être retenue : seul le détourage est alors transmis au réseau et affiché dans l'atelier ; une personne proche ou superposée reste un motif de rejet. Les originaux restent privés. Les MPO décodables sont utilisés uniquement via leur première image. Aucun angle caché ou résultat 3D n'est certifié par ces mesures. Les anciens rejets automatiques sont réexaminés une fois, les exclusions utilisateur sont préservées.
