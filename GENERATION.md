# ColorShift V4 — procédure active

Le projet utilise des réseaux PyTorch propres, initialisés de zéro. Aucun moteur génératif tiers, aucun abonnement. Le détecteur Torchvision préentraîné est réservé au filtrage non génératif. Les anciens poids sont conservés dans local/, indépendamment de la V4.

## Commandes

| Commande | Fonction |
|---|---|
| MISE_A_JOUR.bat | Récupérer la dernière version |
| CARIMAGES.bat | Index gratuit, recherche de photos, association facultative à un exemple TRAIN identifié |
| PREPARER_3DREALCAR.bat | Facultatif : préparer les anciens scans, hors du mode autonome |
| AJOUTER_DONNEES.bat | Préparer un OBJ/GLB autorisé et identifié |
| ENTRAINER.bat | Collecte aléatoire de photos et apprentissage autonome des deux IA, sans 3DRealCar |
| DEMARRER.bat | 2 ou 4 photos principales, jusqu'à 4 références gratuites complémentaires, 20 vues → brouillon 3D |
| ARRETER.bat | Arrêter le worker |
| DIAGNOSTIC_3DREALCAR.bat | Lire les erreurs locales de préparation |

## Références gratuites

CarImages publie un manifeste de métadonnées, pas une banque d'images incluse. Snapshot épinglé affd7bfeb2ac3a46b0122a372eedc02da37cc392 (https://huggingface.co/datasets/carimages/carimages-rights), DOI https://doi.org/10.5281/zenodo.21683771. Import dans local/carimages/index.sqlite. Filtre CC0 et CC BY explicites, pas de SA/NC/ND ni licence inconnue. Recherche par groupe de catalogue (marque/modèle/génération), jusqu'à 12 candidates et 4 confirmées par requête. Licences et restrictions Commons revérifiées, netteté et détecteur automobile, dédoublonnage, validation du modèle exact et des droits tiers. Attribution et hash conservés localement. Pas de restauration des photos supprimées de l'ancien catalogue. CarAPI gratuit (https://github.com/trustcarinfo/carapi) en secours facultatif ; utilise l'identifiant Wikidata renvoyé pour obtenir une photo P18 actuelle et vérifier sa licence Commons. Ce n'est pas nécessairement la même photo que son cache ; un seul angle non garanti. Aucun angle inventé.

CARIMAGES.bat permet aussi d'associer jusqu'à 4 références réelles confirmées à un exemple TRAIN nommé et vérifié. Elles deviennent des entrées supplémentaires à angle inconnu, avec leur provenance, et non des cibles multivues. Les scans anonymes ne sont jamais associés automatiquement à un nom. Les images en ligne non appariées ne sont pas assimilées à une vérité géométrique.

## Apprentissage autonome (actif par défaut)

ENTRAINER.bat lance cs_v4_auto.py. Aucun corpus 3DRealCar nécessaire ; les 96 scans et les poids historiques sont laissés intacts. Le manifeste CarImages déjà importé est réutilisé. Chaque tour tire au hasard des groupes marque/modèle, au maximum 24 candidates et 8 nouvelles photos retenues par défaut. Les générations d'un même modèle restent dans une seule partition train/validation/test. Les licences CC0/CC BY et les restrictions Commons sont revérifiées ; les rejets et suppressions de l'ancienne bibliothèque sont respectés. Filtre local non génératif, rejet des personnes détectées, masque de premier plan approximatif par GrabCut, dédoublonnage, empreintes et attributions. Les photos ne sont pas qualifiées automatiquement comme une variante exacte. La licence du photographe ne certifie pas tous les droits de tiers ; les plaques, personnes non détectées et autres éléments privés peuvent subsister. Aucune publication automatique. Cache local distinct, maximum 6000 références, arrêt si moins de 5 Gio libres. Temporisation réseau et respect des 429/503 ; aucun appel payant.

Les photos réelles n'ont pas de caméra connue. La Photo V4 apprend à reproduire l'apparence visible sur une vue estimée parmi ses vingt sorties ; l'IA 3D reçoit les vingt vues et apprend faiblement par projection différentiable de son occupation sur la silhouette réelle approximative. Ce sont des objectifs de supervision faible, sans cotes métriques ni vérité 3D. Les angles choisis par comparaison sont des hypothèses. Les autres vues ne sont jamais traitées comme des cibles photographiques réelles. Pour ancrer l'apprentissage, ColorShift crée automatiquement 60 formes automobiles procédurales originales et leurs 24 rendus calibrés/occupations 32³ ; elles sont explicitement fictives. Initialisation de zéro, 8 époques Photo/3D puis adaptation initiale par défaut. Les cycles suivants alternent replay calibré et nouvelles photos réelles. Comparaison sur groupes de validation distincts : une paire n'est promue que si les pertes faibles réelles progressent sans dégrader fortement le prior. La validation ne certifie ni les vues cachées ni la fidélité aux modèles commerciaux. Aucun modèle génératif externe.

Lancement continu par défaut jusqu'à ARRETER.bat, reprise de la paire conservée au redémarrage, nouveaux essais au fil du catalogue. Minimum deux groupes réels d'entraînement et deux de validation pour modifier les poids par photos. La première paire peut n'être entraînée que sur le prior : elle est signalée comme telle. Poids sous local/v4-auto-weights, photos sous local/carimages/learning-cache, suivi agrégé issue 6 ; jamais de fichiers/identités/logs bruts envoyés. Les scores sur 100 du mode autonome concernent le prior procédural ; les pertes visibles réelles restent distinctes. En mode CLI fini, --cycles N ; --bootstrap-epochs N règle l'initialisation. Si l'utilisateur souhaite ultérieurement un apprentissage apparié avec de vrais maillages, cs_v4_train.py reste disponible séparément. DEMARRER.bat privilégie la paire autonome valide, sans inventaire des scans.

## Génération et contrôle

Choisir 2 photos avant/arrière, ou 4 avant/arrière/gauche/droite. Le mode base gratuite nécessite au moins 2 références confirmées ; aucun angle garanti. Les références secondaires ne remplacent pas automatiquement un modèle exact. Vingt images RGBA natives 128 × 128, mêmes conventions de caméra que le corpus. Contrôles de silhouette, cadrage, diversité minimale, puis réseau d'occupation et vérification de projection (seuils provisoires IoU minimum .42 / moyenne .60). En cas de rejet, les images sont conservées pour diagnostic ; aucun GLB accepté. La cohérence interne n'est pas une preuve de ressemblance réelle. Le GLB reste brouillon non qualifié, sans cotes indépendantes ni matériaux/pivots segmentés. Rendus 1024 px uniquement dans le mode CLI --render-exact depuis un maillage identifié et vérifié, distinct de la génération neuronale. Les anciennes documentations et scripts remplacés restent récupérables dans l'historique Git ; le banc de qualification historique est conservé séparément.
