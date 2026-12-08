# colorshift-3d-pipeline
ColorShift Photo / ColorShift 3D — V0.2. Prototype non qualifié. BMW M3 Competition G80 2021 pré-restylage, aucun modèle réel inclus. Approche : géométrie source conservée, rendu de 24 vues, export et compression, contrôle indépendant du GLB. Pas de génération libre ni de variante. Préparation sémantique manuelle. Publication du modèle bloquée.

## Installation
Python 3.11+, Blender 4.x, Node.js, KTX-Software, Git LFS. GPU recommandé.
```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
npm install --no-save gltf-validator
npm install -g @gltf-transform/cli
python -m unittest discover -s tests -v
```
Fournir source/vehicle.blend et source/license.json (voir license.example.json), preuve locale et SHA-256. Blender : mètres, Z haut, +X avant, sol Z=0, matériaux CS_* et roues CS_Wheel_*. Préparer pivots, segmentation et AO. Largeur sans rétroviseurs déclarée dans la propriété de scène CS_BodyWidthMeters (contrôle non indépendant).
```sh
python scripts/run.py
python -m http.server 8000
```
Essais dans experiments/runs/, hors Git. best.glb est une candidature uniquement. Code de sortie 2 : publication bloquée. Le viewer attend model3d/base.glb après qualification. Ne jamais déposer les sources privées ni les secrets.
