> Organisation actuelle : trois commandes principales à la racine ; les scripts, tests, outils et composants IA se trouvent dans `moteur/`. Les chemins techniques `scripts/`, `photo/`, `model3d/`, `profiles/`, etc. sont relatifs à ce dossier. Les données `local/` et `source/` restent à leurs emplacements historiques. Voir [le README principal](../README.md).

# ColorShift sur Windows — RTX 4070 Laptop / Intel Core i7

## Premier lancement
1. Installer Git for Windows si necessaire : https://git-scm.com/download/win
2. Ouvrir PowerShell dans le dossier parent (ex. Documents). Executer :
```powershell
git clone https://github.com/ColorShift-FR/colorshift-3d-pipeline.git
cd colorshift-3d-pipeline
```
Le depot est prive : authentification Git Credential Manager via navigateur avec le compte autorise, sans token dans le code.
3. Double-cliquer sur moteur/outils/INSTALLATION.bat. WinGet installe Python 3.11, Blender 4.5 LTS et Node LTS s'ils manquent ; installateur KTX officiel verifie par SHA256. Accepter les dialogues Windows legitimes. Le script cree .venv et installe PyTorch CUDA 12.8 et les dependances.
4. Mettre a jour le pilote NVIDIA si le controle CUDA echoue : https://www.nvidia.com/download/index.aspx . Brancher le portable au secteur. Aucun CUDA Toolkit separe requis pour les roues PyTorch precompilees.
5. Autoriser GitHub CLI dans le navigateur lors de l'installation (compte ColorShift-FR, acces Issues). Puis lancer moteur/outils/CARIMAGES.bat si necessaire, ENTRAINER.bat et DEMARRER.bat selon GENERATION.md ; aucun besoin de moteur/outils/PREPARER_3DREALCAR.bat en mode autonome. moteur/outils/TESTER.bat reste le test technique historique, distinct de la generation.

## Commandes
- moteur/outils/CARIMAGES.bat : index des references gratuites, recherche et association facultative au corpus TRAIN identifie.
- moteur/outils/PREPARER_3DREALCAR.bat : option historique de preparation des scans deja nettoyes.
- ENTRAINER.bat : collecte aleatoire et apprentissage V4 autonome, sans 3DRealCar.
- moteur/outils/INSTALLATION.bat : installation / verification
- DEMARRER.bat : synchronise le depot puis lance la V4, avec 2 ou 4 photos ou references gratuites confirmees
- moteur/outils/TESTER.bat : test technique toujours
- moteur/outils/ARRETER.bat : arret du seul processus ColorShift et ses descendants, pas de Blender ouvert independamment
- MISE_A_JOUR.bat : fetch puis fast-forward uniquement si necessaire, refuse les modifications Git locales
- moteur/outils/DIAGNOSTIC.bat : verifie GPU CUDA, Blender et CLI
- moteur/outils/ENVOYER_RAPPORT.bat : ancien nom conserve ; renvoie seulement les incidents en attente. Aucun resultat, photo, GLB, score ni log brut transmis.

## GPU et stockage
Le choix AUTO utilise OptiX, sinon CUDA, sans retour CPU silencieux. Pour demander CUDA ou CPU : ouvrir PowerShell, definir $env:CS_DEVICE='CUDA' (ou 'CPU'), puis .\moteur/outils/TESTER.bat. Le script local suppose une installation Windows x64, disque libre conseille 30 Go et RAM conseillee 16 Go minimum (32 Go preferable). Aucun test sur ce portable n'a encore ete effectue. L'IA perceptuelle peut telecharger des poids au premier usage. Les caches des poids restent locaux. Les rendus et GLB candidats vont dans experiments/runs/, les etats dans local/ ; ces dossiers sont ignores par Git. Les logs par commande et par essai restent locaux. Ne pas publier un GLB non qualifie.
Test de fumee : 24 images de reference, 24 images reimportees, GLB brut et rapport. Les images du test sont 384 px, pas des references de production. La compression KTX2/Meshopt, DINO/LPIPS et la reconstruction photo-only ne sont pas validees dans ce test. L'export final reste bloque jusqu'aux controles de droits et de qualite.

## Mises a jour et incidents
A chaque DEMARRER/TESTER, Git fetch compare HEAD et origin/main. Aucune fusion forcee ni reinstall inutile. En cas de coupure reseau, demarrage de la derniere version locale, incident en file locale. Si l'historique diverge ou des fichiers suivis ont ete modifies, arret sans ecrasement. Les changements de requirements.txt ou dependencies-version.txt declenchent la remise a niveau des dependances. Les incidents sont des Issues privees : https://github.com/ColorShift-FR/colorshift-3d-pipeline/issues . Seuls etape, code d'erreur normalise et SHA sont transmis ; les journaux complets, resultats et sources restent locaux. Deduplique par revision/etape/code ; un incident deja envoye ne sera pas reposte sur la meme installation. Les incidents en attente sont retentes au prochain lancement ou moteur/outils/ENVOYER_RAPPORT.bat. Pas de push depuis le PC. Les corrections de code sont faites sur GitHub puis recuperees au lancement suivant. GitHub CLI authentifie requis. Le launcher est actuellement un worker local, pas un serveur HTTP permanent ; tout futur serveur devra utiliser bootstrap.ps1 comme point d'entree ou son mecanisme de synchronisation.

Le test Blender distant reste disponible manuellement dans Actions ; il n'est plus lance par les mises a jour de code. Les tests de syntaxe et unitaires restent automatiques. L'authentification GitHub CLI ne remplace pas les identifiants Git existants et ne change pas la configuration globale Git.

## Atelier V4
Trois commandes principales à la racine. Tous les outils secondaires sont dans moteur/outils/. Le navigateur affiche `local/apprentissage/index.html` à partir des sorties réelles, sans service web ni upload. Ouvrir à nouveau via moteur/outils/VOIR_ENTRAINEMENT.bat. Pour une mise à jour, arrêter d'abord le worker via moteur/outils/ARRETER.bat (avant la première migration, ARRETER.bat se trouve encore à la racine).
