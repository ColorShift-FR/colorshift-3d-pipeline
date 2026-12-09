# ColorShift V4 — références réelles → 20 vues → 3D
Prototype expérimental, modèles propres entraînés localement. Procédure active : [GENERATION.md](GENERATION.md).

1. MISE_A_JOUR.bat
2. CARIMAGES.bat (index gratuit de références photo)
3. PREPARER_3DREALCAR.bat ou AJOUTER_DONNEES.bat (corpus réel apparié)
4. ENTRAINER.bat (3D, Photo V4, adaptation 3D)
5. DEMARRER.bat (2 ou 4 photos client, références gratuites facultatives, 20 vues, brouillon GLB)

Ne pas relancer le nettoyage destructif des scans déjà nettoyés. Les anciens poids et données locales restent intacts. ARRETER.bat interrompt le worker ; DIAGNOSTIC_3DREALCAR.bat lit les erreurs locales ; [suivi agrégé](https://github.com/ColorShift-FR/colorshift-3d-pipeline/issues/6). Aucun actif local envoyé. Voir [WINDOWS.md](WINDOWS.md) pour l'installation et [REFERENCES.md](REFERENCES.md) pour les sources et droits.

## Banc de qualification historique (distinct du pipeline V4)
# ColorShift — Photo et 3D
Prototype multi-véhicules non qualifié. La BMW M3 Competition G80 est une référence de régression, pas une contrainte du moteur. Approche géométrie source conservée ; pas de reconstruction photo-only.
## Windows / RTX NVIDIA
Voir [WINDOWS.md](WINDOWS.md). Cloner le depot prive puis lancer INSTALLATION.bat et DEMARRER.bat. Les autres commandes .bat gerent arret, test, diagnostic, mises a jour et remontee des incidents uniquement. Au demarrage, synchronisation fast-forward si nouvelle revision ; si hors ligne, utilisation de la derniere version locale. Sources, poids, résultats détaillés et journaux locaux uniquement ; incidents classés et suivi agrégé de l'apprentissage envoyés aux Issues privées via GitHub CLI, sans push du PC.

## Installation
Python 3.11+, Blender 4.x, Node.js, KTX-Software compatible, Git LFS. GPU recommandé pour les métriques. Les versions d'outils de compression et leur compatibilité restent à tester.
```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
npm install --no-save --package-lock=false @gltf-transform/cli@4 gltf-validator
python -m unittest discover -s tests -v
```
Fournir source/vehicle.blend et source/license.json (voir license.example.json), preuve locale et SHA-256. Blender : mètres, Z haut, +X avant, sol Z=0, matériaux CS_* et roues CS_Wheel_* (quatre empties indépendants). Préparer pivots, segmentation et AO. Largeur sans rétroviseurs déclarée dans la propriété de scène CS_BodyWidthMeters (non indépendante).
```sh
python scripts/run.py --profile profiles/bmw-m3-g80.json --stage photo
python scripts/run.py --profile profiles/bmw-m3-g80.json --stage 3d --reference experiments/runs/<RUN>/reference
python scripts/run.py --profile profiles/bmw-m3-g80.json --stage all
python -m http.server 8000
```
Remplacer <RUN> par le dossier retourné par la première commande, sans les chevrons. La commande all enchaîne les deux stages. Les candidats et preuves sont dans experiments/runs/, hors Git. best.glb n'est pas un produit publié. Code de sortie 2 : publication bloquée. Photo : ancre 256 échantillons à 1024 px, 24 vues, recherche d'un rendu conforme. 3D : export direct, compression Meshopt/KTX2 et décimation prudente des grandes surfaces de carrosserie si nécessaire. Mesures indépendantes par vue. Pas de reconstruction photo-only, ni de retopologie complète.
Le viewer attend model3d/base.glb après qualification. Ne jamais déposer les sources privées ni les secrets. Aucun modèle réel n'a passé les contrôles. Voir RAPPORT_FINAL.md et DECISIONS.md.

## BMW réelle
Voir [BMW.md](BMW.md). IMPORTER_BMW.bat : acquisition officielle et préparation guidée. QUALIFIER.bat : contrôle local perceptuel et compression synthétique. Aucun résultat envoyé.

## Tous véhicules
Voir [VEHICULES.md](VEHICULES.md). DEMARRER demande une identité précise ; IMPORTER_VEHICULE prépare une source locale. Les profils sont distincts et les droits liés au profil SHA256. Un modèle indisponible n'est jamais remplacé par la G80.

## IA ColorShift propres
[GENERATION.md](GENERATION.md) : architectures PyTorch initialisées de zéro, entraînement local avec ENTRAINER.bat et données autorisées, aucun poids génératif tiers. Aucun corpus réel ni checkpoint entraîné fourni à ce stade.

ENTRAINER.bat prépare désormais automatiquement un corpus procédural original et entraîne les deux modèles propres. Voir [GENERATION.md](GENERATION.md). Les véhicules réels restent dépendants d'un corpus autorisé distinct.

AJOUTER_DONNEES.bat construit les exemples réels à partir de GLB autorisés, rend 24 vues et calcule une annotation volumétrique approximative. Voir GENERATION.md. Pour le premier essai, ENTRAINER.bat sans corpus réel crée automatiquement le corpus fictif.

ENTRAINER.bat : apprentissage autonome avec points, alternance Photo/3D, conservation conditionnelle des poids et reprise locale. Voir GENERATION.md. Mode continu par défaut : aucun arrêt sur plateau, pas de relance à chaque cycle. Windows reçoit une demande anti-veille pendant le worker, écran libre de s'éteindre. Arrêt volontaire, erreur technique ou espace disque insuffisant (< 2 Gio).

## Références réelles
[REFERENCES.md](REFERENCES.md) : TELECHARGER_REFERENCES.bat, ACTIVER_REFERENCES.bat, lecture progressive par ENTRAINER.bat dans une branche Photo à angle inconnu et checkpoints isolés. Les données 3D calibrées nécessitent une préparation distincte.

## Suivi sur téléphone
[Issue #6 — apprentissage des IA](https://github.com/ColorShift-FR/colorshift-3d-pipeline/issues/6) : ENTRAINER.bat actualise l'état, les scores agrégés, les cycles, l'observation et la progression au mieux toutes les 60 secondes pendant les étapes instrumentées, ainsi qu'au démarrage et à la fin. Le réseau n'est pas obligatoire : en cas d'échec, la session continue localement et retente aux prochains événements. Une date ancienne signale que l'état n'est plus confirmé. Aucun poids, photo, GLB, chemin, identité de référence, secret ou log brut transmis. L'authentification GitHub CLI existante doit autoriser l'édition de l'issue. ARRETER.bat signale l'arrêt si le worker est arrêté par cette commande. Aucun push ni historique de commits créé par le suivi.

## Priorité temporaire Photo
ENTRAINER.bat sélectionne --focus photo pendant l'acquisition des références 3D. Le réseau 3D est évalué pour non-régression, sans nouvel entraînement de ses poids. La branche d'observation réelle continue à apprendre par lots équilibrés même après la première lecture de toutes les photos approuvées, avec taux d'apprentissage variable et validation fixe. Aperçu d'images générées localement : local/reference-observation/apercu-photo.png. Aucun résultat visuel envoyé sur GitHub.

Photo V2 expérimental : nouvel apprentissage global 64px depuis bruit, meilleure distance sur images générées conservée, anciens checkpoints intacts. Aperçu local : local/reference-observation/apercu-photo-v2.png. Voir GENERATION.md. La distance visuelle est un proxy, pas une certification.

Collecte web mondiale : ENTRAINER.bat présélectionne des photos Commons pendant l'apprentissage ; VERIFIER_PHOTOS_WEB.bat contrôle les candidates avant intégration automatique. Voir REFERENCES.md. Aucune approbation automatique des identités ou du nombre de véhicules.
