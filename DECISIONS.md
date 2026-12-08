# Décisions
- BMW M3 Competition G80 2021 pré-restylage. Pas de géométrie inventée.
- Géométrie licenciée existante plutôt que reconstruction dégradante. Rendu déterministe, 24 vues, alpha pour silhouette.
- Export direct plutôt que photogrammétrie si la source est déjà un maillage. Décimation de grandes surfaces peintes seulement ; retopologie automatique complète absente.
- SIFT avec contrôle d'alignement 3 px, minimum 12 correspondances ; DINOv2-small, LPIPS AlexNet. Aucun score absent ne passe.
- Ancre photo à 128 échantillons ; candidat 16–112, mêmes caméras. L'ancre n'est pas une vérité terrain photographique et ne prouve pas l'authenticité BMW.
- Compression Meshopt sans fusion volontaire de la hiérarchie. Les essais suivants changent le niveau puis le ratio de décimation, un paramètre à la fois. Arrêt au premier candidat conforme ou cinq échecs consécutifs, plafond subprocessus de 3 h. Durée minimale 60 min non réalisée.
- Licence : manifeste et hash obligatoires, preuve contrôlée par une personne compétente.
- Publication GLB bloquée tant que logos, pivots, AO, dimensions finales, performances et droits tiers ne sont pas prouvés.
- Viewer autonome hors WordPress.
- Dépôt privé créé par le propriétaire ; commits via GitHub après confirmation des permissions.

- Windows x64, Blender 4.5 LTS, Python 3.11, CUDA 12.8 via PyTorch 2.8, selection OptiX puis CUDA explicite. Aucun acces distant au PC. Pas de push des sources, modeles ou logs bruts. Rapports synthetiques transmis uniquement par ENVOYER_RAPPORT.bat. Les journaux d'execution restent par essai hors Git.

- Remplace le partage de rapport volontaire : uniquement les incidents structures (etape, code allowliste, SHA) dans Issues, sans resultats ni journaux bruts. Git fetch au lancement, merge --ff-only si revision nouvelle ; hors ligne, version locale. Authentification GH CLI locale, pas de jeton dans le depot. Pas de serveur HTTP nouveau.

- Moteur multi-vehicules : profil documente independant (dimensions, essieux, roues, roles), licence liee par SHA256 au profil. Catalogue local et recherche Sketchfab de pistes, pas de substitution ni d'approbation automatique. BMW uniquement reference ; les contrats non routiers et la reconstruction photo-only restent a developper.

- Exigence utilisateur : architectures et poids génératifs propres, entraînement de zéro. Retrait de l'intégration générative tierce. Bibliothèques de calcul/rendu et métriques indépendantes conservées. V0.1 photo diffusion RGBA 128 et reconstruction quatre vues vers grille 32³. Données réelles autorisées, segmentation et validation commerciale restent indispensables.
