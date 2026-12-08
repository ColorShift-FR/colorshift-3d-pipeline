# Rapport V0.3 — prototype publié, non qualifié
| Mesure | Cible | Résultat réel |
|---|---|---|
| Tests V0.2 locaux | réussite | 5/5 |
| Tests V0.3 | réussite | 6/6 réussis (Actions 48171430471) |
| IoU silhouette | ≥ 0,98 | Non mesuré |
| SSIM contours | ≥ 0,90 | Non mesuré |
| Inliers SIFT | ≥ 0,85 | Non mesuré |
| DINOv2 | ≥ 0,92 | Non mesuré |
| LPIPS | mesure requise | Non mesuré |
| GLB | ≤ 12 Mo / 250 000 triangles | Aucun GLB |
| Textures | KTX2 ≤ 2048 | Non mesuré |
| Dimensions | ±1 % | Non mesuré |
| FPS | 60 PC / 30 mobile | Non mesuré |
| Chargement | <5 s | Non mesuré |
| glTF validator | 0 erreur | Non exécuté |

Code publié sur GitHub ; aucune géométrie source acquise et vérifiée. Blender et GPU indisponibles ici. Durée de 60 minutes non réalisée. Boucles d'essai et sélection codées mais non exécutées sur véhicule. Import Blender du GLB compressé KTX2/Meshopt peut échouer ; prévoir décodage compatible avant rendu indépendant. Les images ancre ne certifient pas l'authenticité du modèle. Droits, logos, largeur indépendante, AO, retopologie, pivots et performances restent non validés. Reconstruction photo-only non implémentée. Aucune publication GLB automatique. WordPress intact. Ne jamais présenter le résultat comme identique.

Contrôle de provenance ajouté après cette exécution : manifeste SHA-256 de la géométrie, licence, caméras et 24 images, vérification des scores avant le stage 3D. Trois nouveaux tests de ce contrôle attendent CI. Ce manifeste protège contre les modifications accidentelles ; il n'est pas une signature ni une preuve indépendante d'authenticité.

## Test technique GitHub 48175086382 (berline originale, non BMW)
24 vues et reimport du GLB brut reussis ; 706748 octets, 0 erreur glTF, IoU minimum 1.0, SSIM contours minimum 0.8729061248583863 (seuil 0.90 non atteint), inliers minimum 0.875. DINOv2, LPIPS, compression, FPS et authenticite BMW non qualifies. Windows : scripts publies, aucun test sur le PC RTX 4070 effectue ici.
