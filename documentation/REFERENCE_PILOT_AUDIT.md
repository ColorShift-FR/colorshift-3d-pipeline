# Audit du pilote de références — 11 décembre 2026

Contrôle visuel des dix captures communiquées par l'utilisateur. Catégories angulaires ColorShift (gauche/droite du véhicule, non de l'écran), pas des poses métriques mesurées. Les résultats sont des observations de l'assistant, pas des annotations humaines confirmées. Ne pas importer ce tableau dans les labels, ni dans les exercices de validation ou d'entraînement. Les cinq autres exemples du pilote ne sont pas examinés ici.

| Groupe | Fichier affiché | Angle visuel approximatif | Meilleure hypothèse SigLIP 2 affichée | Concordance | Avis visuel |
| --- | --- | --- | --- | --- | --- |
| volkswagen/polo/ii | 1984 VW Polo 1.0 (97175554049).jpg | 45° avant gauche | 45° | oui | acceptable |
| mahindra/xylo | Xylo in Himachal Pradesh (10386051946).jpg | 180° arrière | 225° | non | acceptable |
| volkswagen/passat/b7 | VW Passat B7 2.0 TDI DSG Highline Kaschmirbraun Heck.JPG | 135° arrière gauche | 225° | non | bonne |
| land-rover/series-iii | 1975 Land Rover 109" Series III Stawag (9032357558).jpg | 0° avant (légèrement oblique) | 315° | non | neige masquant les détails, à exclure des exercices photographiques |
| bmw/7-series/e32 | BMW 7 Series E32 (4889278678).jpg | 315° avant droit | 45° | non | bonne |
| bmw/g15 | BMW 8 Series (48697971391).jpg | 135° arrière gauche | 225° | non | bonne |
| renault/clio/i | Renault Clio I RT in Specchiolla, Italy (2).jpg | 135° arrière gauche | 135° | oui | acceptable, ombre |
| hyundai/ioniq-5/n | 2023 Hyundai ioniq 5 N Drift Spec.jpg | 45° avant gauche | 45° | oui | bonne, variante modifiée à isoler |
| nio/ec7 | (CHN-Hubei) Showcar Nio EC7 No-plate rear 2024-12-04.jpg | 225° arrière droit | 225° | oui | bonne |
| kia/sportage/nq5 | 26 Kia Sportage X-Pro.jpg | 315° avant droit | 90° | non | bonne |

Sur cet extrait : 4/10 meilleures hypothèses concordent avec les catégories visuelles ; 0/10 angles retenus ; 10/10 décisions de qualité incertaines. Aucun taux de précision des décisions acceptées ne peut être calculé puisque le système s'abstient partout. Ce petit échantillon ne mesure pas la performance sur le corpus complet. Ne pas transformer les marges en probabilités.

## Décision de sécurité

Ne pas appliquer les propositions SigLIP seules au corpus. Ne pas diminuer simplement les seuils : cela ferait accepter des erreurs de direction. Les règles existantes du pilote restent en lecture seule. Les avis humains existants restent prioritaires.

## Prochaine approche à évaluer

Un estimateur d'orientation automobile supervisé, avec contrôle du repère (avant/arrière, côté visible, angle, dessus), et une évaluation qualité distincte (occlusion, neige, détourage, résolution, netteté et variante). Le jeu Car Full View est une piste de données spécialisées : https://github.com/fort-cyber/car-orientation (licence du jeu annoncée Apache 2.0 ; droits des poids et conditions de redistribution à vérifier séparément). Ne pas introduire de poids externes avant vérification de leur provenance, licence et compatibilité.

Conserver ces dix cas comme exemples de diagnostic. Toute adaptation fondée sur eux doit être testée ensuite sur des références réelles indépendantes, couvrant toutes les catégories, avec des annotations vérifiées. Mesurer séparément la précision, la couverture et les confusions gauche/droite. Une validation automatique de tout le corpus reste soumise à l'accord de l'utilisateur.
