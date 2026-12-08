# Journal
V0.1 : Git disponible, Blender, GitHub CLI et GPU non détectés. Aucun rendu ni modèle évalué.
V0.2 : Ajout SIFT, DINOv2, LPIPS, caméras fixes, licence/hash, boucle de candidats, KTX2, tests CI. Cinq tests unitaires synthétiques réussis localement. Pas d'exécution Blender, DINOv2, LPIPS, compression ni validation réelle. Notebook et Dockerfile préparés mais non exécutés.
2026-12-08 : dépôt privé créé par le propriétaire ; accès en écriture confirmé ; documentation et structure publiées.
V0.3 : tests V0.2 relancés localement, 5/5 réussis. Scripts publiés avec séparation photo/3d, ancre photo, décimation ciblée, arrêt conservateur, nouveau test Pareto et CI. Viewer, guide, notebook et licence mis à jour. Pas de mesures automobiles ni de test Blender. Les nouveaux scripts attendent CI. Aucun asset publié.

- Actions 48171221790 et 48171430471 : succès ; 6/6 tests dans le second journal ; release-gate ignoré (push, pas de véhicule). Ajout d'un verrou de provenance et de trois tests synthétiques, exécution Blender désactivant les scripts intégrés.

- Test Blender 48172599966 : Blender 4.0.2 a créé fixture.blend ; prepare.py a rejeté hauteur 1.450 m vs 1.433 m (écart 1,186 %), aucun rendu. Cause identifiée dans le loft du toit : z0+0.09 dépassait le sommet voulu. Correction locale du profil, actualisation des matrices des roues, tolérance ±1 % inchangée. Actions v6 (node24 vérifié dans action.yml), logs Blender inclus même en échec. Nouvel essai lancé par push.

- Test 48173106662 : contrôle dimensionnel franchi, neutral.blend créé. Rendu bloqué par Blender Ubuntu 4.0.2 compilé sans OpenImageDenoiser. Correctif : CS_DENOISE=0 uniquement pour le smoke test, défaut production inchangé. Journaux distincts par destination. Aucun score de fidélité obtenu.

- Test 48173947459 : génération et rendu des 24 références réalisés, artefact 16222853481 disponible. Export GLB bloqué par NumPy absent dans Python 3.12 intégré à Blender Ubuntu, malgré NumPy présent dans Python 3.11 de la CI. Ajout python3-numpy et préflight dans Blender. Aucun GLB ni score de fidélité obtenu. Test de berline originale, pas BMW.
