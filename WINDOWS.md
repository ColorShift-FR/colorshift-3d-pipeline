# ColorShift sur Windows — RTX 4070 Laptop / Intel Core i7

## Premier lancement
1. Installer Git for Windows si necessaire : https://git-scm.com/download/win
2. Ouvrir PowerShell dans le dossier parent (ex. Documents). Executer :
```powershell
git clone https://github.com/ColorShift-FR/colorshift-3d-pipeline.git
cd colorshift-3d-pipeline
```
Le depot est prive : authentification Git Credential Manager via navigateur avec le compte autorise, sans token dans le code.
3. Double-cliquer sur INSTALLATION.bat. WinGet installe Python 3.11, Blender 4.5 LTS et Node LTS s'ils manquent ; installateur KTX officiel verifie par SHA256. Accepter les dialogues Windows legitimes. Le script cree .venv et installe PyTorch CUDA 12.8 et les dependances.
4. Mettre a jour le pilote NVIDIA si le controle CUDA echoue : https://www.nvidia.com/download/index.aspx . Brancher le portable au secteur. Aucun CUDA Toolkit separe requis pour les roues PyTorch precompilees.
5. Double-cliquer sur DEMARRER.bat. Sans source, il execute le test technique sur une berline originale. Avec source/vehicle.blend et source/license.json, il lance les deux chaines de production candidates. Le test ne valide pas la ressemblance BMW.

## Commandes
- INSTALLATION.bat : installation / verification
- DEMARRER.bat : test ou chaine candidate selon presence de la source
- TESTER.bat : test technique toujours
- ARRETER.bat : arret du seul processus ColorShift et ses descendants, pas de Blender ouvert independamment
- MISE_A_JOUR.bat : git pull --ff-only, refuse les modifications Git locales
- DIAGNOSTIC.bat : verifie GPU CUDA, Blender et CLI
- ENVOYER_RAPPORT.bat : partage volontaire du resume technique uniquement, apres pull et verification de la branche et du remote. Aucun fichier source ni GLB transmis. Configure git user.name/user.email si necessaire.

## GPU et stockage
Le choix AUTO utilise OptiX, sinon CUDA, sans retour CPU silencieux. Pour demander CUDA ou CPU : ouvrir PowerShell, definir $env:CS_DEVICE='CUDA' (ou 'CPU'), puis .\TESTER.bat. Le script local suppose une installation Windows x64, disque libre conseille 30 Go et RAM conseillee 16 Go minimum (32 Go preferable). Aucun test sur ce portable n'a encore ete effectue. L'IA perceptuelle peut telecharger des poids au premier usage. Les caches des poids restent locaux. Les rendus et GLB candidats vont dans experiments/runs/, les etats dans local/ ; ces dossiers sont ignores par Git. Les logs par commande et par essai restent locaux. Ne pas publier un GLB non qualifie.
Test de fumee : 24 images de reference, 24 images reimportees, GLB brut et rapport. Les images du test sont 384 px, pas des references de production. La compression KTX2/Meshopt, DINO/LPIPS et la reconstruction photo-only ne sont pas validees dans ce test. L'export final reste bloque jusqu'aux controles de droits et de qualite.
