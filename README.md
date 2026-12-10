# ColorShift — Photo V6 2K et IA 3D

**Trois commandes à la racine :**
- `DEMARRER.bat` : génération complète, références → 20 vues → 3D.
- `MISE_A_JOUR.bat` : synchronisation GitHub.
- `ENTRAINER.bat` : collecte et apprentissage des deux IA, avec atelier visuel.

**Option mobile :** `MOBILE.bat` ouvre l'atelier privé iPhone, dans une fenêtre séparée. [Configuration et sécurité](documentation/MOBILE.md).

## Où trouver quoi

| Dossier | Contenu |
|---|---|
| [moteur/photo](moteur/photo/) | IA Photo |
| [moteur/model3d](moteur/model3d/) | IA 3D |
| [moteur/outils](moteur/outils/) | Arrêt, diagnostic, installation, aperçu |
| [moteur/scripts](moteur/scripts/) | Orchestration et collecte |
| [documentation](documentation/) | Guides, licences et historique |
| local/ (privé, non versionné) | Index CarImages, photos, poids et créations d'entraînement |
| source/ (privé, non versionné) | Sources et véhicules importés |

Les dépendances Python existantes restent dans .venv pour éviter une réinstallation et préserver leurs chemins. Les dépendances Node sont rangées dans moteur/node_modules si la migration est possible sans conflit. Les anciens résultats experiments/runs restent à leur emplacement pour ne pas casser les références absolues. Le moteur accède aux dossiers privés via des jonctions Windows, sans copie des données. Aucun fichier privé n'est envoyé sur GitHub.

**Première migration depuis l'ancienne disposition :** arrêter le worker avec l'ancien outils/ARRETER.bat, lancer MISE_A_JOUR.bat, puis ENTRAINER.bat (ou DEMARRER.bat). La nouvelle commande initialise les jonctions. En cas de conflit, arrêt sans écrasement. Les fichiers inconnus restent en place.

Atelier : `local/apprentissage/index.html`, ou `moteur/outils/VOIR_ENTRAINEMENT.bat` après initialisation. Arrêt : `moteur/outils/ARRETER.bat`. [Suivi agrégé](https://github.com/ColorShift-FR/colorshift-3d-pipeline/issues/6).

- [Utilisation et apprentissage Photo V6 2K](documentation/GENERATION.md)
- [Installation Windows](documentation/WINDOWS.md)
- [Références et droits](documentation/REFERENCES.md)

Photo V6 apprend les étages 512/1024/2048 sur les véritables pixels des cibles disponibles et renforce la supervision des angles. Les sorties 2K et GLB restent expérimentales. La 3D est suspendue jusqu'au contrôle Photo. Les modèles propres, le plafond de cinq références et l'apprentissage autonome sont inchangés. Aucun besoin de 3DRealCar.
