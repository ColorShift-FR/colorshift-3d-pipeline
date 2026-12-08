# ColorShift — Photo et 3D
Prototype V0.3 non qualifié. BMW M3 Competition G80 2021 pré-restylage, pas de véhicule réel inclus. Approche géométrie source conservée ; pas de variantes.
## Windows / RTX NVIDIA
Voir [WINDOWS.md](WINDOWS.md). Cloner le depot prive puis lancer INSTALLATION.bat et DEMARRER.bat. Les autres commandes .bat gerent arret, test, diagnostic, mises a jour et remontee des incidents uniquement. Au demarrage, synchronisation fast-forward si nouvelle revision ; si hors ligne, utilisation de la derniere version locale. Resultats et journaux locaux uniquement ; incidents classes envoyes aux Issues privees via GitHub CLI, sans push du PC.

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
python scripts/run.py --stage photo
python scripts/run.py --stage 3d --reference experiments/runs/<RUN>/reference
python scripts/run.py --stage all
python -m http.server 8000
```
Remplacer <RUN> par le dossier retourné par la première commande, sans les chevrons. La commande all enchaîne les deux stages. Les candidats et preuves sont dans experiments/runs/, hors Git. best.glb n'est pas un produit publié. Code de sortie 2 : publication bloquée. Photo : ancre 256 échantillons à 1024 px, 24 vues, recherche d'un rendu conforme. 3D : export direct, compression Meshopt/KTX2 et décimation prudente des grandes surfaces de carrosserie si nécessaire. Mesures indépendantes par vue. Pas de reconstruction photo-only, ni de retopologie complète.
Le viewer attend model3d/base.glb après qualification. Ne jamais déposer les sources privées ni les secrets. Aucun modèle réel n'a passé les contrôles. Voir RAPPORT_FINAL.md et DECISIONS.md.

## BMW réelle
Voir [BMW.md](BMW.md). IMPORTER_BMW.bat : acquisition officielle et préparation guidée. QUALIFIER.bat : contrôle local perceptuel et compression synthétique. Aucun résultat envoyé.
