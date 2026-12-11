@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Environnement Python absent. Installer ColorShift avant ce test.
    pause
    exit /b 2
)
set "CUDA_VISIBLE_DEVICES="
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "HF_HUB_DISABLE_XET=1"
set "HF_HUB_ETAG_TIMEOUT=10"
set "HF_HUB_DOWNLOAD_TIMEOUT=60"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
echo Test IA independant - 15 references - aucune annotation appliquee.
echo Arreter l'entrainement avant ce test.
echo Verification des dependances Car Full View...
".venv\Scripts\python.exe" -c "from datasets import load_dataset; from importlib.metadata import version; from packaging.version import Version; assert Version('3.6') <= Version(version('datasets')) < Version('5')"
if errorlevel 1 (
    echo Installation de la dependance CFV manquante ou incompatible...
    ".venv\Scripts\python.exe" -m pip install "datasets>=3.6,<5"
    if errorlevel 1 (
        echo Installation impossible. Consulter les erreurs pip ci-dessus.
        pause
        exit /b 4
    )
    ".venv\Scripts\python.exe" -c "from datasets import load_dataset; from importlib.metadata import version; from packaging.version import Version; assert Version('3.6') <= Version(version('datasets')) < Version('5')"
    if errorlevel 1 (
        echo La dependance CFV reste inutilisable. Test interrompu.
        pause
        exit /b 5
    )
)
".venv\Scripts\python.exe" -u "moteur\scripts\cs_reference_pilot.py" --standalone
set "CS_EXIT=%ERRORLEVEL%"
echo Code de sortie du test : %CS_EXIT%
if exist "moteur\local\apprentissage\reference-pilot.html" start "" "moteur\local\apprentissage\reference-pilot.html"
pause
exit /b %CS_EXIT%
