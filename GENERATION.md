# ColorShift V4 — procédure active

Le projet utilise des réseaux PyTorch propres, initialisés de zéro. Aucun moteur génératif tiers, aucun abonnement. Le détecteur Torchvision préentraîné est réservé au filtrage non génératif. Les anciens poids sont conservés dans local/, indépendamment de la V4.

## Commandes

| Commande | Fonction |
|---|---|
| MISE_A_JOUR.bat | Récupérer la dernière version |
| CARIMAGES.bat | Index gratuit, recherche de photos, association facultative à un exemple TRAIN identifié |
| PREPARER_3DREALCAR.bat | Transformer les scans déjà nettoyés en données appariées |
| AJOUTER_DONNEES.bat | Préparer un OBJ/GLB autorisé et identifié |
| ENTRAINER.bat | 3D → Photo V4 → adaptation 3D, par défaut 20 + 20 + 5 époques supplémentaires |
| DEMARRER.bat | 2 ou 4 photos principales, jusqu'à 4 références gratuites complémentaires, 20 vues → brouillon 3D |
| ARRETER.bat | Arrêter le worker |
| DIAGNOSTIC_3DREALCAR.bat | Lire les erreurs locales de préparation |

## Références gratuites

CarImages publie un manifeste de métadonnées, pas une banque d'images incluse. Snapshot épinglé affd7bfeb2ac3a46b0122a372eedc02da37cc392 (https://huggingface.co/datasets/carimages/carimages-rights), DOI https://doi.org/10.5281/zenodo.21683771. Import dans local/carimages/index.sqlite. Filtre CC0 et CC BY explicites, pas de SA/NC/ND ni licence inconnue. Recherche par groupe de catalogue (marque/modèle/génération), jusqu'à 12 candidates et 4 confirmées par requête. Licences et restrictions Commons revérifiées, netteté et détecteur automobile, dédoublonnage, validation du modèle exact et des droits tiers. Attribution et hash conservés localement. Pas de restauration des photos supprimées de l'ancien catalogue. CarAPI gratuit (https://github.com/trustcarinfo/carapi) en secours facultatif ; utilise l'identifiant Wikidata renvoyé pour obtenir une photo P18 actuelle et vérifier sa licence Commons. Ce n'est pas nécessairement la même photo que son cache ; un seul angle non garanti. Aucun angle inventé.

CARIMAGES.bat permet aussi d'associer jusqu'à 4 références réelles confirmées à un exemple TRAIN nommé et vérifié. Elles deviennent des entrées supplémentaires à angle inconnu, avec leur provenance, et non des cibles multivues. Les scans anonymes ne sont jamais associés automatiquement à un nom. Les images en ligne non appariées ne sont pas assimilées à une vérité géométrique.

## Apprentissage

Les scans préparés contiennent 24 rendus calibrés à 128 px, une occupation approximative 32³ et des captures réelles à angle inconnu. Séparation train/validation/test par groupe connu ou par scan anonyme ; absence de garantie d'indépendance par modèle pour les anonymes. Le prétraitement des scans bruts retire le sol et le décor de manière heuristique sur une copie de travail et estime les axes. Il ne garantit pas la segmentation ni l'avant ; les sources originales ne sont pas modifiées. La commande destructive NETTOYER_3DREALCAR.bat n'est pas à relancer sur un lot déjà nettoyé.

V4 : encodeur d'images et d'angles avec indication explicite de la disponibilité de la pose ; latent commun, priorité aux photos principales, jusqu'à 4 références secondaires. Entraînement supervisé sur les vues et la géométrie correspondantes, pas sur des angles fictifs d'images isolées. Les poids v4 restent sous local/v4-weights ; entraînement initial nécessaire. Les métriques agrégées seules sont disponibles sur l'issue privée 6, jamais les images, noms, chemins, poids ni journaux.

## Génération et contrôle

Choisir 2 photos avant/arrière, ou 4 avant/arrière/gauche/droite. Le mode base gratuite nécessite au moins 2 références confirmées ; aucun angle garanti. Les références secondaires ne remplacent pas automatiquement un modèle exact. Vingt images RGBA natives 128 × 128, mêmes conventions de caméra que le corpus. Contrôles de silhouette, cadrage, diversité minimale, puis réseau d'occupation et vérification de projection (seuils provisoires IoU minimum .42 / moyenne .60). En cas de rejet, les images sont conservées pour diagnostic ; aucun GLB accepté. La cohérence interne n'est pas une preuve de ressemblance réelle. Le GLB reste brouillon non qualifié, sans cotes indépendantes ni matériaux/pivots segmentés. Rendus 1024 px uniquement dans le mode CLI --render-exact depuis un maillage identifié et vérifié, distinct de la génération neuronale. Les anciennes documentations et scripts remplacés restent récupérables dans l'historique Git ; le banc de qualification historique est conservé séparément.
