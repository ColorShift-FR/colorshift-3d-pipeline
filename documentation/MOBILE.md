# ColorShift Mobile — atelier privé

Première version web installable sur iPhone. Aucun calcul neuronal local sur iOS ; le PC conserve le corpus, les poids, le GPU et les fichiers. Le téléphone sert à superviser et à corriger.

## 1. Sur le PC Windows

- Attendre la sauvegarde du cycle courant, puis arrêter le worker avec `moteur/outils/ARRETER.bat`.
- Exécuter `MISE_A_JOUR.bat`, puis `ENTRAINER.bat` comme d'habitude (conserver l'activation LPIPS/DINO si configurée).
- Lancer `MOBILE.bat` dans une **deuxième fenêtre**. Le superviseur Mobile reste indépendant de l'entraînement. Si LPIPS/DINO étaient activés, lancer Mobile depuis PowerShell avec `$env:COLORSHIFT_PERCEPTUAL='1'` afin que les prochains démarrages à distance héritent de ce réglage. Le serveur n'installe aucune dépendance supplémentaire.
- Noter le code privé aléatoire affiché par la console Mobile. Il change à chaque lancement manuel de MOBILE.bat, mais reste identique lors d'un rechargement automatique après mise à jour. Ne pas l'envoyer sur GitHub ou dans une conversation.
- Test PC : ouvrir `http://127.0.0.1:8765/` et saisir le code.

## 2. Accès distant privé (Tailscale Serve)

Installer Tailscale sur le PC et l'iPhone depuis les canaux officiels ; connecter les deux appareils au même réseau privé (tailnet). Restreindre les membres autorisés à accéder au PC. Ne pas utiliser Funnel, un tunnel Cloudflare public, ni ouvrir un port sur la box.

Dans PowerShell **administrateur**, vérifier que le port HTTPS Tailscale 8443 est libre :

```powershell
tailscale serve status
tailscale serve --bg --https=8443 http://127.0.0.1:8765
```

Autoriser HTTPS/MagicDNS si Tailscale le demande. Vérifier que le résultat indique un service disponible uniquement dans le tailnet. Ouvrir sur l'iPhone l'URL HTTPS exacte affichée, par exemple `https://nom-pc.nom-tailnet.ts.net:8443/` (exemple fictif, ne pas copier). La configuration de Serve persiste, mais le serveur Python Mobile et le worker doivent être relancés après un redémarrage du PC.

Dans Safari : Partager → Sur l'écran d'accueil → Ouvrir comme app web si proposé → Ajouter. Se connecter avec le code de la console. Tester hors du Wi-Fi domestique (4G/5G) avec Tailscale actif. Le serveur est volontairement lié uniquement à 127.0.0.1, pas à l'adresse LAN.

Pour retirer uniquement ce partage, sans réinitialiser les autres services :

```powershell
tailscale serve --https=8443 http://127.0.0.1:8765 off
```

Fermer la console Mobile ou Ctrl+C coupe le service. Le PC doit rester allumé et connecté à Internet. Ne pas faire de publication publique.

## 3. Fonctions

- Suivi des cycles et du batch, pertes, nombre de références, exercices 2K, angles, détails, textures, validation et état de la porte 3D. Actualisation toutes les 10 secondes à l'écran ; un suivi ancien n'est pas assimilé à un apprentissage actif.
- Photos : original réduit et masque, modèle, résolution, provenance, licence ; avis accepté, refusé (motif), annulation. Un refus mobile est ajouté aux exclusions lors du prochain chargement des références. Les fichiers et poids existants sont conservés ; l'annulation ne lève pas les autres exclusions (manuelles, légales ou automatiques). L'approbation est un avis humain, pas un certificat d'identité ou de licence.
- Pilotage : demander une pause temporaire entre les cycles puis reprendre ; le programme reste ouvert. Le panneau **Programmes Windows** permet aussi d'arrêter réellement l'apprentissage après sauvegarde, de lancer l'apprentissage arrêté, de relancer, de mettre à jour à l'arrêt, ou d'enchaîner arrêt → mise à jour → relance. La requête est liée à l'identifiant unique du worker ; elle ne supprime pas le verrou et ne tue aucun processus. Le worker quitte lui-même et libère son verrou. Les opérations sont sérialisées, et les scripts Windows utilisent un verrou système de fichier partagé entre lancement et mise à jour.
- Mise à jour : uniquement la branche main du dépôt existant, fast-forward, avec refus des modifications locales et absence de relance en cas d'échec. Les commandes sont fixes, sans arguments shell fournis par le client. Après mise à jour, le superviseur recharge le serveur Mobile ; la session authentifiée est conservée lors des rechargements supervisés. La première installation du correctif nécessite toutefois une nouvelle connexion si l'ancien serveur a déjà invalidé le cookie. La déconnexion explicite révoque les cookies même après mise à jour ; un nouveau lancement manuel de MOBILE.bat génère un nouveau code et invalide les anciennes sessions. Les résultats restent enregistrés localement. Un arrêt n'est confirmé qu'après disparition du verrou ; un worker ancien, un verrou bloqué ou une installation nécessaire demandent une intervention sur le PC. Les démarrages à distance ne lancent pas l'installation interactive. Le mode DEMARRER.bat (choix interactif du véhicule) n'est pas piloté par cette version.
- Galerie : vingt vues effectivement générées par le PC, sélection d'une vue, signalement du défaut, atelier visuel complet (dont diagnostic 3D rotatif si disponible), photo 2K d'exemple et téléchargement GLB si disponible. Les signalements sont liés au hash de la galerie ; une galerie périmée est refusée. Les images signalées sont conservées pour analyse.
- Pas de fonction hors ligne ni d'entraînement neuronal sur iPhone ; les signalements de vues ne modifient pas encore les pertes du modèle. La collecte et l'entraînement restent effectués par le PC.

## 4. Données locales

`local/mobile/reviews/` : un fichier JSON par identifiant Commons ; `local/mobile/feedback/` : motif, numéro de vue, hash de galerie et copie PNG de la vue ; `local/mobile/control.json` : pause demandée. `local/mobile/stop.json` : demande d'arrêt liée au PID et au jeton du worker ; `local/mobile/program-state.json` : état de la commande ; `local/mobile/program.log` : sortie des scripts lancés à distance, à consulter sur le PC. Ces fichiers restent dans local/ non versionné. Aucune écriture directe du journal de collecte ou du fichier de poids.

Le serveur n'expose que les routes prévues, avec un code de session aléatoire, cookie HttpOnly/SameSite Strict/Secure sur HTTPS, contrôle d'origine des écritures, pas de CORS et pas de chemin arbitraire. Seules les commandes de cycle de vie explicitement listées peuvent exécuter les scripts Windows du dépôt. Tailscale doit rester privé. Ce prototype n'est pas conçu pour un service public multi-utilisateur.

## 5. Vérifications

Depuis la racine :
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s moteur\neural_tests -p test_mobile.py -v
```

Les tests couvrent les routes privées, les refus de requêtes externes, les exclusions réellement lues par le collecteur, les commandes de pause/reprise et les signalements associés à une galerie. Les essais réels iPhone/Windows/Tailscale restent à effectuer.

## Mise à niveau depuis Mobile V1

Une dernière mise à jour manuelle est requise : arrêter l'ancien worker après sauvegarde, fermer l'ancienne console MOBILE, lancer MISE_A_JOUR.bat, puis relancer MOBILE.bat et ENTRAINER.bat (ou utiliser le nouveau bouton Démarrer). Les workers et serveurs déjà en mémoire ne reçoivent pas les nouveaux mécanismes avant leur redémarrage. L'adresse Tailscale ne change pas. Le nouveau serveur demande un nouveau code lors de cette installation manuelle.

## Choisir la référence des 20 vues

Dans l'onglet **20 vues**, rechercher un modèle déjà présent dans le corpus, puis utiliser ce modèle, demander **Autre référence**, ou revenir à la **Rotation automatique**. Le bouton de sélection existe également dans chaque dossier de références. Le choix reste enregistré jusqu'au suivant, et s'applique au prochain aperçu de fin de cycle ; il ne démarre pas un entraînement arrêté. Le moteur vérifie les exclusions, licences et fichiers avec le filtre habituel et utilise seulement des références compatibles (une seule photo si nécessaire). Si le choix est indisponible, l'aperçu automatique est utilisé et l'état le signale. Les exercices et scores de validation restent indépendants. La galerie affiche la demande en attente puis se rafraîchit lorsque l'aperçu est publié. Aucune suppression de photo ou de poids.

## Annoter les angles réels

Dans **Références → Angles à renseigner**, ouvrir un dossier et choisir l'angle réellement visible sur chaque photo, puis **Enregistrer l’angle**. Gauche/droite désigne le côté du véhicule, non celui de l'écran. Choisir la hauteur la plus proche ; laisser « Angle inconnu » si incertain. Les annotations sont réversibles, liées au hash de l'original et chargées au début du cycle suivant. La répartition train/validation/test reste intacte ; les photos de validation annotées servent seulement à la mesure. L'onglet Suivi distingue les angles synthétiques des angles réels validés. Pour la porte 3D, annoter notamment des ensembles multivues cohérents de validation (au moins quatre cibles dans deux familles). Ne pas supprimer `local/mobile/angle-labels/`, les exclusions ou les signalements lors des mises à jour.

## Galerie à neuf vues

L'onglet « 9 vues » présente huit orientations autour du véhicule et une vue verticale du dessus. L'ancien aperçu à vingt vues reste consultable jusqu'à la première publication du nouveau moteur ; il est signalé comme ancien. Les signalements restent liés à l'aperçu exact et sont limités au nombre de vues présentes. Les annotations historiques sont conservées et l'angle « Dessus » est ajouté.

## Lire le suivi qualité (V9)

Le suivi sépare la qualité des voitures réelles, les angles réels annotés, les tests géométriques sur véhicules fictifs, le raffinement 2K et les statistiques du corpus. Chaque mesure affiche sa définition, son seuil expérimental et son état (« objectif atteint », « à améliorer », « à mesurer »). Les seuils V9 sont indicatifs pour les rapports plus anciens. Le rapport du dernier candidat est distingué de la porte 3D du modèle retenu ; aucune moyenne ne représente un pourcentage global d'apprentissage. Les exercices 2K sont des mises à jour, pas des photos réussies. Les seuils et calculs de l'entraînement ne sont pas modifiés par cette présentation.

## Test IA Car Full View de quinze références (lecture seule)

SigLIP 2 est retiré du pilote. Les anciens résultats sont invalidés par l'identifiant du nouveau protocole ; la sélection précédente est réutilisée uniquement si les empreintes des images et les filtres locaux correspondent. Aucun avis humain ou label d'entraînement n'est modifié. Le cache partagé Hugging Face de SigLIP n'est pas effacé automatiquement : il peut être utilisé par un autre programme.

Le nouveau classificateur est entraîné localement sur [CFV Dataset](https://huggingface.co/datasets/fort-cyber/CFV-Dataset), révision e17aaeb4860b33757c582a57e5a05e70ec40b10e, Apache-2.0. Il s'agit d'une adaptation ColorShift sur caractéristiques DINOv2 Small gelées, pas du ConvNeXt officiel dont les poids et leur licence distincte n'ont pas pu être vérifiés. Le téléchargement du corpus représente environ 1,66 Go, auquel s'ajoutent les caches de caractéristiques. Un échantillon de frames à pas de cinq degrés et leurs miroirs est encodé en CPU, par blocs sauvegardés atomiquement ; le classificateur apprend ensuite pendant 20 époques. Le split test officiel doit avoir des identités distinctes. Les scores et la couverture sont vérifiés avant de retenir un angle : accuracy test >=80 %, rappel minimal >=60 %, concordance des trois entrées (original, détourage, miroir inversé), score moyen >=0,65 et marge >=0,20. Ces seuils sont expérimentaux, non calibrés sur ColorShift.

CFV utilise 45° avant droit, alors que ColorShift utilise 45° avant gauche ; le mapping applique explicitement l'inversion d'azimut. La vue du dessus n'est pas couverte. Les contrôles qualité indépendants examinent résolution native, composantes du masque, contraste et mention explicite de neige dans le titre. Ils restent prudents : aucun avis positif définitif ni détection générale d'obstruction n'est revendiqué. Ne pas injecter les résultats dans les labels d'entraînement ou de validation. Les 15 propositions sont affichées dans Mobile et dans l'atelier PC. L'apprentissage Photo/3D reste inchangé.

Lancement : après arrêt du moteur, MISE_A_JOUR.bat puis TEST_REFERENCES.bat (ou démarrage normal après installation des dépendances). Les caches intermédiaires sont repris ; les photos restent locales. Les états téléchargement, extraction, apprentissage et analyse sont visibles. Le test doit être évalué sur les références réelles avant toute extension.

Citation : Catruna, A., Betiu, P., Tertes, E., Ghita, V., Radoi, E., Mocanu, I., Dascalu, M. (2023). Car Full View Dataset: Fine-Grained Predictions of Car Orientation from Images. Electronics 12(24), 4947. https://doi.org/10.3390/electronics12244947

## Déploiement CFV sur le corpus (11 décembre 2026)

Après accord utilisateur sur le pilote (14/15 angles rapportés corrects), le démarrage normal lance CFV sur CPU, en réutilisant le checkpoint local `cfv-orientation-v1/orientation.pt`. Il vérifie les références admissibles, puis analyse les images originales, détourées et réfléchies. Les prédictions sont enregistrées séparément dans `local/mobile/cfv-auto`, avec empreintes des deux images. Les références nouvelles ou modifiées sont traitées aux scans suivants. Les avis humains et les angles humains sont prioritaires ; un angle humain explicitement remis à inconnu désactive la proposition CFV. Aucun fichier photo n'est supprimé.

Les huit angles CFV suffisamment fiables sont utilisés dans le split train comme pseudo-labels (poids 0,60 contre 1 pour un angle manuel). Les reconstructions observées CFV peuvent superviser le raffinement natif haute résolution. Les cibles de validation gardent exclusivement les labels humains pour les métriques d'angles et de nouvelles vues. Une référence déjà admissible qui passe les contrôles techniques et reçoit un angle fiable obtient un avis automatique positif ; les contrôles ne prouvent pas l'absence de neige ou d'occlusion. Les exclusions automatiques sont réversibles et concernent uniquement l'entraînement ; les cas incertains restent accessibles. Les vues du dessus ne sont pas couvertes ; les mentions explicites dans le titre déclenchent une abstention. Des vues du dessus sans titre explicite peuvent être confondues avec les autres vues. Les propositions restent corrigeables dans Mobile. Les compteurs de propositions CFV ne sont pas les totaux de décisions humaines. Pour désactiver l'application et le processus, utiliser `COLORSHIFT_CFV_AUTO=0` avant le démarrage du moteur. Les poids Photo/3D ne sont pas réinitialisés.
