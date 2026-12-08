# Journal
V0.1 : Git disponible, Blender, GitHub CLI et GPU non détectés. Aucun rendu ni modèle évalué.
V0.2 : Ajout SIFT, DINOv2, LPIPS, caméras fixes, licence/hash, boucle de candidats, KTX2, tests CI. Cinq tests unitaires synthétiques réussis localement. Pas d'exécution Blender, DINOv2, LPIPS, compression ni validation réelle. Notebook et Dockerfile préparés mais non exécutés.
2026-12-08 : dépôt privé créé par le propriétaire ; accès en écriture confirmé ; documentation et structure publiées.
V0.3 : tests V0.2 relancés localement, 5/5 réussis. Scripts publiés avec séparation photo/3d, ancre photo, décimation ciblée, arrêt conservateur, nouveau test Pareto et CI. Viewer, guide, notebook et licence mis à jour. Pas de mesures automobiles ni de test Blender. Les nouveaux scripts attendent CI. Aucun asset publié.

- Actions 48171221790 et 48171430471 : succès ; 6/6 tests dans le second journal ; release-gate ignoré (push, pas de véhicule). Ajout d'un verrou de provenance et de trois tests synthétiques, exécution Blender désactivant les scripts intégrés.

- Test Blender 48172599966 : Blender 4.0.2 a créé fixture.blend ; prepare.py a rejeté hauteur 1.450 m vs 1.433 m (écart 1,186 %), aucun rendu. Cause identifiée dans le loft du toit : z0+0.09 dépassait le sommet voulu. Correction locale du profil, actualisation des matrices des roues, tolérance ±1 % inchangée. Actions v6 (node24 vérifié dans action.yml), logs Blender inclus même en échec. Nouvel essai lancé par push.

- Test 48173106662 : contrôle dimensionnel franchi, neutral.blend créé. Rendu bloqué par Blender Ubuntu 4.0.2 compilé sans OpenImageDenoiser. Correctif : CS_DENOISE=0 uniquement pour le smoke test, défaut production inchangé. Journaux distincts par destination. Aucun score de fidélité obtenu.

- Test 48173947459 : génération et rendu des 24 références réalisés, artefact 16222853481 disponible. Export GLB bloqué par NumPy absent dans Python 3.12 intégré à Blender Ubuntu, malgré NumPy présent dans Python 3.11 de la CI. Ajout python3-numpy et préflight dans Blender. Aucun GLB ni score de fidélité obtenu. Test de berline originale, pas BMW.

- Test GitHub 48175086382 : succes reel du round-trip Blender sur berline generique. 24 vues, GLB brut 706748 octets, glTF-Validator 0 erreur, IoU min 1.0, SSIM contours min 0.8729061248583863 (echec seuil 0.90), inliers min 0.875. DINO/LPIPS/compression non mesures. Artefact 16223214336, retention 7 jours. Aucun modele BMW qualifie.
- Adaptation Windows : Python 3.11 + PyTorch 2.8 CUDA 12.8, Blender 4.5 LTS, OptiX/CUDA, CLI Node local et KTX 4.4.2 verifie. Lancement supervise, arret cible, pull sans fusion forcee et rapport local explicite. CI Windows de syntaxe/tests, installation complete et GPU non executes ici.

- Mise a jour automatique au lancement, synchronisation des dependances si manifeste modifie, file incidents hors Git avec deduplication et tests synthetiques. Ancienne commande rapport conservee mais ne transmet plus les resultats. CI Windows de syntaxe et tests ; authentification, installation et envoi reel a tester sur PC.

- Installation Windows utilisateur : GitHub CLI 2.106.1 installe, auth status non connecte a interrompu le script sous PowerShell. Correctif : traiter le code de sortie sans erreur native terminante, reactiver temporairement les invites GH, proposer auth login --web, poursuivre l'installation locale si auth indisponible. Aucun test d'authentification reel effectue ici.

- Generalisation multi-vehicules : tests synthetiques des dimensions et topologies voiture/moto/camion, detection de demande inconnue. Recherche de pistes commerciales annoncees sur Sketchfab et creation guidee du profil. Tests reels des autres vehicules et reconstruction photo-only non effectues.

- Correction de périmètre : retrait des moteurs génératifs préentraînés, ajout de CSPhoto et CSReconstruction initialisés aléatoirement, entraînement local, contrat de corpus, test neural synthétique. Aucun résultat de génération réelle ni poids appris sur véhicule fournis.
